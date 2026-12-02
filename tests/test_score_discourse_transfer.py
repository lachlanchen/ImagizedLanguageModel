"""Regression checks for the terminal dictionary review. No model is loaded."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
import random
from zipfile import ZipFile

from PIL import Image
import pytest

from scripts import score_discourse_transfer as scorer


def png(n):
    image = Image.new("L", (32, 32), 255)
    image.putpixel((0, n % 32), n // 32)
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    """A complete fictional packet with identifiable rasters and fake export bytes."""
    packet = tmp_path / "dictionary-transfer"
    packet.mkdir()
    pages, assignments = {}, []
    panels = [("origins24", 24), ("natural", 16), ("hypothetical", 8)]
    for panel, size in panels:
        for i in range(size):
            case = f"origin/{i:03}" if panel == "origins24" else f"natural-edits/{i:02}/{panel}"
            idx = len(pages)
            source, question = png(idx), png(100 if panel == "origins24" else 101)
            focus = panel != "origins24" and i < 8
            for j, arm in enumerate(scorer.ARMS):
                answer = png(200 + idx * 3 + j)
                assignments.append((case, arm, source, question, answer))
            pages[case] = scorer.Page(
                case,
                panel,
                scorer.digest(source),
                scorer.digest(question),
                scorer.digest(png(200 + idx * 3)),
                f"{panel}-{i}" if focus else None,
                i if focus else None,
            )
    monkeypatch.setattr(scorer, "roster", lambda: pages)
    random.Random(37).shuffle(assignments)
    ledger = []
    with ZipFile(packet / "answers.zip", "w") as named, ZipFile(packet / "review.zip", "w") as masked:
        for rid, (case, arm, source, question, answer) in zip(scorer.IDS, assignments, strict=True):
            for leaf, blob in zip(scorer.LEAVES, (source, question, answer), strict=True):
                masked.writestr(f"{rid}/{leaf}.png", blob)
            named.writestr(f"{case}/{arm}.png", answer)
            trace = (
                dict(archived_passage=True)
                if arm == "reader"
                else dict(steps=2, stopped=True, trace=[0, -1], logp=[-0.5, -0.3])
            )
            ledger.append(
                dict(case=case, arm=arm, review=rid, trace=trace, pixels_file_sha256=scorer.digest(answer))
            )
    weights = {}
    for arm in scorer.ARMS[1:]:
        run = tmp_path / arm
        run.mkdir()
        (run / "model.safetensors").write_bytes(arm.encode())
        (run / "motors.zip").write_bytes(b"fixture")
        weights[arm] = scorer.file_hash(run / "model.safetensors")
        write(
            run / "complete.json",
            dict(
                arm=arm,
                reason="final",
                families=1_000_000,
                sequences=2_000_000,
                steps=62_500,
                weights_sha256=weights[arm],
                motors_sha256=scorer.digest(b"fixture"),
            ),
        )
    write(
        packet / "emissions.json",
        dict(
            cases=48,
            sources=scorer.RELEASES,
            ledger=ledger,
            weights=weights,
            blind=scorer.file_hash(packet / "review.zip"),
            raw=scorer.file_hash(packet / "answers.zip"),
        ),
    )
    return packet


def mark(packet):
    scorer.prepare(packet)
    form = scorer.load(packet / "scoring/form.json")
    for row in form["rows"]:
        row["verdict"] = dict(
            grounded=True,
            grammatical_both=False,
            unsupported=False,
            change_correct=True if row["expected_change_fact"] else None,
            note="Fixture.",
        )
    return form


def frozen(packet):
    filled = packet / "votes.json"
    write(filled, mark(packet))
    return scorer.freeze(packet, filled)


def test_archived_pixels_and_original_verdicts():
    if not (scorer.ROOT / "artifacts/grounded_ink_eval/inputs/pages.json").exists():
        pytest.skip("The sealed grounded-ink source and edit manifests are workstation artifacts")
    result = scorer.historical_check()
    old = result[scorer.ORIGINS]
    assert [old["counts"][a]["origins24"]["grounded"] for a in ("reader", "literal", "learned")] == [
        22,
        15,
        18,
    ]
    assert old["outputs"] == 72 and old["distinct_verdicts"] == 56
    new = result[scorer.INK]
    assert new["outputs"] == new["distinct_verdicts"] == 72
    assert [
        new["pairs"][a]["counts"]["all"]["both_preserved"] for a in ("reader", "ordinary", "witnessed")
    ] == [8, 0, 0]
    assert new["pairs"]["reader"]["counts"]["scope"]["both_preserved"] == 2
    assert new["pairs"]["reader"]["counts"]["claim"]["both_preserved"] == 6
    assert new["pairs"]["reader"]["counts"]["all"]["both_complete"] == 0


def test_mask_and_freeze_do_not_parse_arm_map(rehearsal):
    packet = rehearsal
    (packet / "emissions.json").write_bytes(b"opaque and deliberately unparsable")
    seal = frozen(packet)
    form = (packet / "scoring/form.json").read_text()
    assert not any(a in form for a in (*scorer.ARMS, '"arm"', "natural-edits", "origin/"))
    assert sum(r["expected_change_fact"] is not None for r in json.loads(form)["rows"]) == 48
    assert seal == scorer.file_hash(packet / "scoring/frozen.json")
    assert not (packet / "scoring/result.json").exists()


def test_freeze_and_score_exact_counts(rehearsal):
    packet = rehearsal
    seal = frozen(packet)
    write(packet / "votes.json", [])
    scorer.score(packet, seal)
    result = scorer.load(packet / "scoring/result.json")
    assert result["verdict_sha256"] == seal and len(result["cases"]) == 48
    assert len({r["id"] for arms in result["cases"].values() for r in arms.values()}) == 144
    assert result["qualified"] is False
    assert [result["counts"]["paired"][p]["scheduled"] for p in ("origins24", "natural", "hypothetical")] == [
        24,
        16,
        8,
    ]
    assert result["pairs"]["ordinary"]["counts"]["scope"]["both_preserved"] == 2
    assert result["thresholds"]["complete_origins"] == dict(
        observed=0, minimum=12, denominator=24, passed=False
    )
    assert result["thresholds"]["naming_facts"]["passed"]
    assert result["thresholds"]["both_versions"]["passed"]
    with pytest.raises(ValueError, match="Changed frozen.json"):
        scorer.score(packet, "0" * 64)


def test_gate_edges_and_both_versions(rehearsal):
    packet = rehearsal
    form = mark(packet)
    ledger = {r["review"]: r for r in scorer.load(packet / "emissions.json")["ledger"]}
    for row in form["rows"]:
        entry = ledger[row["id"]]
        if entry["arm"] != "paired":
            continue
        case, vote = entry["case"], row["verdict"]
        if case.startswith("origin/"):
            i = int(case.split("/")[1])
            vote["grounded"] = i < 20
            vote["grammatical_both"] = i < 13
            vote["unsupported"] = i == 12
        if case == "natural-edits/00/natural":
            vote["change_correct"] = False
        if case == "natural-edits/05/hypothetical":
            vote["unsupported"] = True
    write(packet / "votes.json", form)
    scorer.score(packet, scorer.freeze(packet, packet / "votes.json"))
    r = scorer.load(packet / "scoring/result.json")
    assert r["qualified"] and [g["observed"] for g in r["thresholds"].values()] == [12, 20, 6]
    assert r["pairs"]["paired"]["counts"]["scope"]["both_preserved"] == 1
    assert r["pairs"]["paired"]["counts"]["claim"]["both_preserved"] == 5
    for axis in ("complete_origins", "naming_facts", "both_versions"):
        cases = deepcopy(r["cases"])
        if axis == "both_versions":
            cases["natural-edits/01/hypothetical"]["paired"]["change_correct"] = False
        else:
            cases["origin/000"]["paired"]["complete" if axis == "complete_origins" else "naming_fact"] = False
        gates = scorer.summarize(cases, scorer.roster())
        assert not gates["qualified"] and not gates["thresholds"][axis]["passed"]


def test_known_single_sentence_rejects_blanket_correct():
    template = {
        "packet_sha256": {},
        "rubric": scorer.RUBRIC,
        "rows": [
            dict(
                id="example",
                png={"source": "s"},
                sha256=dict(zip(("source", "answer"), scorer.ONE_SENTENCE)),
                expected_change_fact=None,
                verdict=dict.fromkeys(scorer.RUBRIC),
            )
        ],
    }
    filled = deepcopy(template)
    filled["rows"][0]["verdict"] = dict(
        grounded=True, grammatical_both=True, unsupported=False, change_correct=None, note="All correct."
    )
    with pytest.raises(ValueError, match="verified single sentence"):
        scorer.validate_votes(template, filled, set())


def test_mask_binding_and_focus_checks(rehearsal):
    form = mark(rehearsal)
    template = scorer.load(rehearsal / "scoring/form.json")
    slot = next(r for r in form["rows"] if r["expected_change_fact"])
    slot["verdict"]["change_correct"] = None
    with pytest.raises(ValueError, match="Wrong focus verdict"):
        scorer.validate_votes(template, form, set())
    slot["verdict"]["change_correct"] = True
    with pytest.raises(ValueError, match="Blank answer credited"):
        scorer.validate_votes(template, form, {slot["id"]})
    twin = next(r for r in form["rows"] if r["png"]["source"] == slot["companion_source_png"])
    twin["sha256"]["answer"] = slot["sha256"]["answer"]
    with pytest.raises(ValueError, match="Changed review binding"):
        scorer.validate_votes(template, form, set())
    next(r for r in template["rows"] if r["id"] == twin["id"])["sha256"]["answer"] = slot["sha256"]["answer"]
    with pytest.raises(ValueError, match="Identical answer credited"):
        scorer.validate_votes(template, form, set())


@pytest.mark.parametrize("fault", ["answer", "source", "weight", "coverage", "reader", "trace"])
def test_named_join_rejects_substitution(rehearsal, fault):
    packet = rehearsal
    path = packet / "emissions.json"
    emitted = scorer.load(path)
    ledger = emitted["ledger"]
    if fault == "answer":
        # Receipt, named ZIP and changed choice SHA agree. Masked answer still differs.
        bad = next(r for r in ledger if r["arm"] == "ordinary")
        with ZipFile(packet / "answers.zip") as z:
            contents = {name: z.read(name) for name in z.namelist()}
        altered = png(999)
        contents[f"{bad['case']}/ordinary.png"] = altered
        bad["pixels_file_sha256"] = scorer.digest(altered)
        with ZipFile(packet / "answers.zip", "w") as z:
            for name, data in contents.items():
                z.writestr(name, data)
        emitted["raw"] = scorer.file_hash(packet / "answers.zip")
    elif fault == "source":
        a, b = [r for r in ledger if r["arm"] == "paired"][:2]
        a["review"], b["review"] = b["review"], a["review"]
    elif fault == "weight":
        (packet.parent / "paired/model.safetensors").write_bytes(b"wrong export")
    elif fault == "coverage":
        ledger[-1] = ledger[0]
    elif fault == "reader":
        pages = scorer.roster()
        first = next(iter(pages))
        pages[first] = replace(pages[first], original_answer="0" * 64)
    else:
        next(r for r in ledger if r["arm"] == "ordinary")["trace"]["steps"] = 9
    write(path, emitted)
    seal = frozen(packet)
    with pytest.raises(ValueError):
        scorer.score(packet, seal)
    assert not (packet / "scoring/result.json").exists()


def test_changed_packet_or_frozen_verdict_rejected(rehearsal):
    packet = rehearsal
    seal = frozen(packet)
    votes = scorer.load(packet / "votes.json")
    votes["rows"][0]["verdict"]["note"] = "Revised after freezing."
    write(packet / "votes.json", votes)
    with pytest.raises(ValueError, match="Different frozen"):
        scorer.freeze(packet, packet / "votes.json")
    with (packet / "review.zip").open("ab") as stream:
        stream.write(b"post-freeze change")
    with pytest.raises(ValueError, match="Packet changed"):
        scorer.score(packet, seal)


def test_prepare_mask_from_real_archived_controls(tmp_path):
    """Exercise the production mask on 144 previously judged PNGs without new votes."""
    if not (scorer.ROOT / "artifacts/grounded_ink_eval/inputs/pages.json").exists():
        pytest.skip("Requires the two sealed input manifests")
    pages = scorer.roster()
    assignments = []
    for release, controls in (
        (scorer.ORIGINS, ("reader", "literal", "learned")),
        ("grounded_ink_pages", ("reader", "ordinary", "witnessed")),
    ):
        with ZipFile(scorer.ARCHIVES / (release + ".zip")) as z:
            older = release == scorer.ORIGINS
            question = z.read("question.png" if older else "inputs/question.png")
            for p in pages.values():
                if (p.panel == "origins24") != older:
                    continue
                case = p.case.removeprefix("natural-edits/")
                source = z.read(f"{case}/page.png" if older else f"inputs/{case}.png")
                for control in controls:
                    answer = z.read(f"{case}/{control}.png" if older else f"outputs/{case}/{control}.png")
                    assignments.append((source, question, answer))
    random.Random(61).shuffle(assignments)
    with ZipFile(tmp_path / "review.zip", "w") as masked:
        for rid, triplet in zip(scorer.IDS, assignments, strict=True):
            for name, blob in zip(scorer.LEAVES, triplet, strict=True):
                masked.writestr(f"{rid}/{name}.png", blob)
    for opaque in ("answers.zip", "emissions.json"):
        (tmp_path / opaque).write_bytes(b"Deliberately opaque during review")
    scorer.prepare(tmp_path)
    form = scorer.load(tmp_path / "scoring/form.json")
    assert all(a not in json.dumps(form) for a in scorer.ARMS)
    assert sum(r["expected_change_fact"] is not None for r in form["rows"]) == 48
    # A faulty form filler is a negative control, never a historical or terminal grade.
    for r in form["rows"]:
        r["verdict"] = dict(
            grounded=True,
            grammatical_both=True,
            unsupported=False,
            change_correct=True if r["expected_change_fact"] else None,
            note="All correct.",
        )
    write(tmp_path / "invalid.json", form)
    with pytest.raises(ValueError, match="verified single sentence"):
        scorer.freeze(tmp_path, tmp_path / "invalid.json")
    assert not (tmp_path / "scoring/frozen.json").exists()
