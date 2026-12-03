"""Independent evaluation checks using constructed pages and labels only."""

from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile

import pytest

from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.standalone_page import pack
from scripts import score_visual_edit_utility as audit
from scripts.etym import prepare_decontext as data
from scripts.natural_reason_data import runs


def manifest(s, i):
    return dict(
        id=s["id"],
        component=s["title"],
        manifest_index=i,
        article_sha256=data.h(data.title_key(s["title"])),
        paragraph_sha256=data.h(s["paragraph"]),
        sentence_sha256=data.h(s["sentence"]),
    )


def source(i, title, sentence):
    return dict(
        id=str(i),
        title=title,
        paragraph=sentence,
        span=[0, len(sentence)],
        sentence=sentence,
        sections=["History"],
    )


def test_manifest_selection_skips_both_types_and_stops():
    rows = [
        manifest(source(i, f"Title {name}", f"Sentence {i}."), i)
        for i, name in enumerate("AABACCDDE")
    ]
    picked = audit.select_manifest(iter(rows), earlier=3, fresh=3)
    assert picked["fresh"] == [rows[i] for i in (4, 6, 8)]
    assert picked["skipped_after_calibration"] == dict(
        calibration_component=1, repeated_fresh_component=2
    )
    assert audit.ordered_records(iter(rows), picked["fresh"]) == picked["fresh"]
    rows[8]["article_sha256"] = rows[1]["article_sha256"]
    with pytest.raises(ValueError, match="title"):
        audit.select_manifest(iter(rows), earlier=3, fresh=3)


def proposal(choices, utility, logp, full, restricted, pointer):
    return dict(
        candidates=choices,
        utility=utility,
        logp=logp,
        sequence_sha256=list(map(audit.base.sequence_digest, choices)),
        full_index=full,
        restricted_index=restricted,
        pointer_index=pointer,
    )


def test_decisions_check_ties_legality_and_scores():
    page = dict(sentence=["a"], title=["b"], section=[], before=[], after=[])
    candidates = [["a"], ["b"], []]
    tied = proposal(candidates, [0, 1, 1], [-1, -1, 0], 1, 2, 2)
    assert audit.check_decisions(tied, page) == dict(
        full=["b"], restricted=[], pointer=[]
    )
    zero = proposal(candidates, [0, 0, -1], [0, 0, 0], 0, 0, 0)
    assert all(v == ["a"] for v in audit.check_decisions(zero, page).values())
    for change in (
        {"utility": [0, float("nan"), 0]},
        {"full_index": 2},
        {"sequence_sha256": []},
        {"pointer_index": True},
        {"candidates": [["a"], ["b"], ["z"]]},
    ):
        with pytest.raises(ValueError):
            audit.check_decisions(tied | change, page)


@pytest.mark.parametrize(
    "gains,losses,p,passes",
    [
        (5, 0, 1 / 32, True),
        (4, 0, 1 / 16, False),
        (0, 0, 1, False),
        (5, 1, 7 / 64, False),
    ],
)
def test_sign_test_and_other_requirements(gains, losses, p, passes):
    pair = dict(net=gains - losses, gains=gains, losses=losses)
    pairs = {a: pair.copy() for a in audit.ARMS[1:]}
    pairs["exchanged"]["net"] = 5
    summary = dict(pages=256, full_vs=pairs)
    verdict = audit.decision(summary, 256)
    assert verdict["one_sided_sign_test"]["p"] == p
    assert verdict["qualifies"] == passes
    pairs["old"]["net"] = 0
    assert not audit.decision(summary, 256)["qualifies"]


def write_png(archive, name, image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    blob = buf.getvalue()
    archive.writestr(name, blob)
    return audit.base.digest(blob)


def test_pixels_cyclic_donors_pair_counts_and_original_specimens(tmp_path):
    sources = [
        source(0, "Kit", "It ran."),
        source(1, "Ray", "She won."),
        source(2, "Lou", "Why?"),
    ]
    cohort = [manifest(s, i) for i, s in enumerate(sources)]
    refs, cases = [], []
    with ZipFile(tmp_path / "pages.zip", "w") as z:
        for i, s in enumerate(sources):
            donor = sources[(i + 1) % len(sources)]
            sent, title = s["sentence"], s["title"]
            words = sent.split()[1:]
            changed = " ".join([title, *words])
            swapped = " ".join([donor["title"], *words])
            original = [sent, changed, ""]
            utility = [0, 1, -1] if i != 2 else [0, 0, -1]
            full = 1 if i != 2 else 0
            texts = dict(
                full=original[full],
                restricted=sent,
                pointer="",
                old=sent,
                identity=sent,
                exchanged=swapped,
            )
            case = dict(
                id=s["id"],
                component=title,
                manifest_index=i,
                status="ok",
                donor_id=donor["id"],
                arms={},
                proposals={},
            )
            for field, other in (("source", s), ("exchanged_source", donor)):
                regions = dict(
                    zip(
                        audit.base.FIELDS,
                        map(runs, audit.base.input_fields(other)),
                        strict=True,
                    )
                )
                regions["sentence"] = runs(sent)
                case[field] = f"{i:03d}/{field}.png"
                case[field + "_sha256"] = write_png(z, case[field], pack(regions))
            for k, t in texts.items():
                name = f"{i:03d}/{k}.png"
                case["arms"][k] = dict(
                    image=name,
                    sha256=write_png(z, name, picture(runs(t))),
                    sequence=audit.base.text_keys(t),
                )
            case["proposals"]["original"] = proposal(
                list(map(audit.base.text_keys, original)),
                utility,
                [-1, -2, 0],
                full,
                0,
                2,
            )
            case["proposals"]["exchanged"] = proposal(
                list(map(audit.base.text_keys, [sent, swapped])),
                [0, 1],
                [-1, 0],
                1,
                1,
                1,
            )
            cat = ["DONE", "UNNECESSARY", "IMPOSSIBLE"][i]
            target = [changed] if i == 0 else [sent] if i == 1 else []
            annotation = dict(
                category=cat,
                original_sentence=sent,
                decontextualized_sentence=changed if i == 0 else "",
            )
            refs.append(
                dict(
                    id=s["id"],
                    annotations=[annotation] * (2 if i == 0 else 1),
                    targets=target,
                )
            )
            cases.append(case)
    with ZipFile(tmp_path / "pages.zip") as z:
        audit.verify(cases, cohort, sources, z)
        for key, value in (
            ("donor_id", "2"),
            ("source_sha256", "wrong"),
            ("status", "unrenderable"),
        ):
            corrupted = deepcopy(cases)
            corrupted[0][key] = value
            with pytest.raises(ValueError):
                audit.verify(corrupted, cohort, sources, z)
        changed_case = deepcopy(cases)
        changed_case[0]["proposals"]["original"]["utility"][1] = -0.1
        with pytest.raises(ValueError, match="decision"):
            audit.verify(changed_case, cohort, sources, z)
        rows = [
            audit.score_case(c, s, r)
            for c, s, r in zip(cases, sources, refs, strict=True)
        ]
        summary = audit.summarize(rows)
        assert summary["full_vs"]["identity"] == dict(
            both=0, gain_ids=["0"], loss_ids=["1"], gains=1, losses=1, neither=1, net=0
        )
        assert summary["exact_votes"]["full"] == 2
        assert summary["feasible"] == summary["shortlist_ceiling"] == 2
        assert summary["prior_writers_and_copy_union"] == 1
        assert summary["full_exact_outside_prior_writers_and_copy"] == 1
        selected = audit.specimens(tmp_path / "samples.zip", rows, cases, refs, z)
        with ZipFile(tmp_path / "samples.zip") as out:
            for category in ("gain", "loss"):
                i = selected[category]["panel_index"]
                for arm in audit.ARMS:
                    assert out.read(f"{category}/{arm}.png") == z.read(
                        cases[i]["arms"][arm]["image"]
                    )
                assert audit.base.decode_png(
                    out.read(f"{category}/human/reference-000.png")
                ) == audit.base.text_keys(refs[i]["targets"][0])
        assert audit.sample_cases(rows[2:])["altered_comparator"] == 0


def test_wrong_freeze_never_opens_dev_stores(tmp_path, monkeypatch):
    (tmp_path / "freeze.json").write_bytes(b"{}")
    monkeypatch.setattr(audit, "WORK", tmp_path)
    for name in ("inputs", "references"):
        monkeypatch.setattr(data, name, lambda _: pytest.fail("opened real dev store"))
    with pytest.raises(ValueError, match="freeze SHA-256"):
        audit.run("0" * 64)
