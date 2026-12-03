"""Synthetic-only tests for the fresh development block and copy motor."""

from contextlib import ExitStack
from copy import deepcopy
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from scripts import score_decontext_span_writer as score
from scripts.etym import prepare_decontext
from scripts.natural_reason_data import runs
from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.standalone_page import pack


def test_motor_against_exhaustive_edits():
    for sentence in ([], ["a"], ["a", "b", "a"], ["b", "b", "a"]):
        fields = dict(
            title=["a", "b"],
            section=["b", "a"],
            before=[],
            sentence=sentence,
            after=["c"],
        )
        copies = {()} | {
            tuple(words[left:right])
            for words in fields.values()
            for left in range(len(words))
            for right in range(left + 1, len(words) + 1)
        }
        reachable = {
            tuple(sentence[:i]) + copy + tuple(sentence[j:])
            for i in range(len(sentence) + 1)
            for j in range(i, len(sentence) + 1)
            for copy in copies
        }
        for n in range(len(sentence) + max(map(len, fields.values())) + 2):
            for goal in product("abc", repeat=n):
                plan = score.motor_witness(fields, list(goal))
                assert (plan is not None) == (goal in reachable)
                if plan is None or plan.get("keep"):
                    continue
                i, j = plan["remove"]
                span = plan["copy"]
                mid = fields[span[0]][span[1] : span[2]] if span else []
                assert tuple(sentence[:i] + mid + sentence[j:]) == goal


def png(im):
    b = BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def fixture(root):
    b = score.base
    # Four distinct failure/success stages, an impossible item, a missing source and a copy loss.
    sentences = [
        "It sang.",
        "He ran.",
        "She left.",
        "Ship sailed.",
        "Why now?",
        "Other.",
        "This ends.",
    ]
    titles = ["Mira", "Theo", "Ari", "Blue", "Letters", "Error", "End"]
    answers = [
        "Mira sang.",
        "Theo ran.",
        "Ari left.",
        "Blue Moon sailed.",
        None,
        "Other.",
        "This ends.",
    ]
    articles = ["a", "b", "b", "c", "d", "d", "e"]
    sources = []
    refs = []
    blocks = {}
    for i, (sent, title, target) in enumerate(
        zip(sentences, titles, answers, strict=True)
    ):
        s = dict(
            id=f"case-{i}",
            title=title,
            sections=["Moon"],
            sentence=sent,
            paragraph=sent,
            article_url=articles[i],
            span=[0, len(sent)],
        )
        sources.append(s)
        category = (
            "IMPOSSIBLE"
            if target is None
            else "UNNECESSARY"
            if target == sent
            else "DONE"
        )
        annotations = [
            dict(
                category=category,
                original_sentence=sent,
                decontextualized_sentence=target or "",
            )
        ]
        if i == 0:
            annotations = annotations * 2 + [
                dict(
                    category="IMPOSSIBLE",
                    original_sentence=sent,
                    decontextualized_sentence="",
                )
            ]
        refs.append(
            dict(
                id=s["id"], annotations=annotations, targets=[target] if target else []
            )
        )
    for which in ("neural", "old"):
        work = root / which
        work.mkdir()
        classes = []
        with ZipFile(work / "pixels.zip", "w") as z:
            for i, s in enumerate(sources):
                if i == 5:
                    classes.append(
                        dict(
                            id=s["id"], status="unrenderable", reason="fixture failure"
                        )
                    )
                    continue
                page = pack(
                    {
                        k: runs(t)
                        for k, t in zip(b.FIELDS, b.input_fields(s), strict=True)
                    }
                )
                name = f"{i:03d}/source.png"
                raw = png(page)
                z.writestr(name, raw)
                original = s["sentence"]
                choices = [original]
                if i < 2:
                    choices.append(answers[i])
                if i in (1, 6):
                    choices.append("")
                emitted = (
                    (answers[0] if i == 0 else "" if i in (1, 6) else original)
                    if which == "neural"
                    else (answers[1] if i == 1 else original)
                )
                candidates = [b.text_keys(t) for t in choices]
                row = dict(
                    id=s["id"],
                    status="ok",
                    source=name,
                    source_sha256=b.digest(raw),
                    donor_id="case-" + str([1, 3, 3, 4, 6, None, 0][i]),
                    arms={},
                    candidates=candidates,
                    reachable=sorted(b.sequence_digest(t) for t in candidates),
                    exchanged_candidates=[b.text_keys(original)],
                    exchanged_reachable=[b.sequence_digest(b.text_keys(original))],
                )
                for arm, text in (
                    ("identity", original),
                    ("trained", emitted),
                    ("exchanged", original),
                ):
                    data = png(picture(runs(text)))
                    p = f"{i:03d}/{arm}.png"
                    z.writestr(p, data)
                    row["arms"][arm] = dict(
                        image=p, sha256=b.digest(data), sequence=b.text_keys(text)
                    )
                classes.append(row)
        blocks[which] = classes
    with ZipFile(root / "exchanged_inputs.zip", "w") as z:
        for i, case in enumerate(blocks["neural"]):
            if case["status"] != "ok":
                continue
            j = next(j for j, s in enumerate(sources) if s["id"] == case["donor_id"])
            regions = dict(
                zip(b.FIELDS, map(runs, b.input_fields(sources[j])), strict=True)
            )
            regions["sentence"] = runs(sources[i]["sentence"])
            data = png(pack(regions))
            z.writestr(case["source"], data)
            for cases in blocks.values():
                cases[i].update(
                    exchanged_source=case["source"],
                    exchanged_source_sha256=b.digest(data),
                )
    return sources, refs, blocks


def test_paired_block_and_failures(tmp_path):
    sources, refs, blocks = fixture(tmp_path)
    prefix = [dict(id=f"previous-{i}") for i in range(256)]

    def join():
        return iter(prefix + refs)

    with ZipFile(tmp_path / "neural/pixels.zip") as za, ZipFile(
        tmp_path / "old/pixels.zip"
    ) as zb, ZipFile(tmp_path / "exchanged_inputs.zip") as ze:

        def evaluate(a, b, refs_fn=join, start=256):
            return score.score_block(
                a, b, iter(prefix + sources), refs_fn, za, zb, ze, start, len(sources)
            )[0]

        neural, old = blocks["neural"], blocks["old"]
        rows = evaluate(neural, old)
        assert [r["manifest_index"] for r in rows] == list(range(256, 263))
        assert [r["stage"] for r in rows] == [
            "exact",
            "ranking_missed",
            "shortlist_missed",
            "motor_unreachable",
            "no_feasible_reference",
            "missing_output",
            "ranking_missed",
        ]
        assert rows[1]["changed_from_copy"]["trained"]  # all-white answer retained
        summary = score.summarize(rows)
        assert (summary["full_motor_ceiling"], summary["shortlist_ceiling"]) == (4, 3)
        assert summary["trained_vs"]["old"]["gain_ids"] == ["case-0"]
        assert summary["trained_vs"]["old"]["loss_ids"] == ["case-1", "case-6"]
        assert (
            summary["exact_votes"]["trained"] == 2 and summary["exact"]["trained"] == 1
        )
        assert (
            rows[3]["targets"][0]["motor_witness"] is None
        )  # "Blue Moon" crosses fields

        def unopened():
            pytest.fail("reference bank opened for invalid freeze")

        wrong = deepcopy(old)
        wrong[1]["donor_id"] = "case-2"
        with pytest.raises(ValueError, match="donor"):
            evaluate(neural, wrong, unopened)
        with pytest.raises(ValueError, match="source IDs"):
            evaluate(neural, old, unopened, start=255)
        bad = deepcopy(neural)
        bad[0]["reachable"] = []
        with pytest.raises(ValueError, match="candidate hashes"):
            evaluate(bad, old, unopened)
        bad = deepcopy(neural)
        bad[0]["exchanged_candidates"].append(score.base.text_keys("Mira sang."))
        bad[0]["exchanged_reachable"] = sorted(
            map(score.base.sequence_digest, bad[0]["exchanged_candidates"])
        )
        with pytest.raises(ValueError, match="Illegal neural shortlist"):
            evaluate(bad, old, unopened)
        with pytest.raises(ValueError, match="reference block"):
            evaluate(neural, old, lambda: iter(prefix + refs[::-1]))
    protocol = tmp_path / "protocol"
    protocol.write_bytes(b"registered")
    kwargs = dict(
        start=256, count=len(sources), protocol=protocol, public=tmp_path / "public"
    )
    for which in ("neural", "old"):
        work = tmp_path / which
        model = work / "weight"
        model.write_bytes(which.encode())
        freeze = dict(
            cases=blocks[which],
            writer=which,
            development_start=256,
            development_count=len(sources),
            exchanged_inputs_sha256=score.base.file_digest(
                tmp_path / "exchanged_inputs.zip"
            ),
            protocol_sha256=score.base.file_digest(protocol),
            weights_sha256=score.base.file_digest(model),
            pixels_sha256=score.base.file_digest(work / "pixels.zip"),
            source_builder_sha256=score.base.file_digest(
                Path(prepare_decontext.__file__)
            ),
        )
        raw = json.dumps(freeze).encode()
        (work / "emissions.json").write_bytes(raw)
        k = "" if which == "neural" else "old_"
        kwargs[k + "model"] = model
        kwargs[k + "work"] = work
        kwargs["expected" if which == "neural" else "old_emissions_sha256"] = (
            score.base.digest(raw)
        )
    files = ["exchanged_inputs.zip"] + [
        f"{arm}/{name}"
        for arm in ("old", "neural")
        for name in ("emissions.json", "pixels.zip")
    ]
    seal = dict(
        files={f: score.base.file_digest(tmp_path / f) for f in files},
        protocol_sha256=score.base.file_digest(protocol),
        weights_sha256=score.base.file_digest(kwargs["model"]),
    )
    (tmp_path / "freeze.json").write_text(json.dumps(seal))
    (tmp_path / "dev.references.jsonl.gz").write_bytes(b"synthetic")
    with ExitStack() as stack:
        stack.enter_context(patch.object(prepare_decontext, "WORK", tmp_path))
        stack.enter_context(
            patch.object(
                prepare_decontext,
                "inputs",
                side_effect=lambda _: iter(prefix + sources),
            )
        )
        mocked = stack.enter_context(
            patch.object(prepare_decontext, "references", side_effect=lambda _: join())
        )
        with pytest.raises(ValueError, match="freeze|Frozen"):
            score.save_scores(**(kwargs | {"old_emissions_sha256": "0" * 64}))
        mocked.assert_not_called()
        with pytest.raises(ValueError, match="arm or block"):
            score.save_scores(**(kwargs | {"start": 255}))
        mocked.assert_not_called()
        score.save_scores(**kwargs)
        mocked.assert_called_once_with("dev")
    result = json.loads((kwargs["public"] / "score.json").read_text())
    assert result["manifest"] == dict(split="dev", start=256, count=7)
    assert result["specimens"]["gain"]["manifest_index"] == 256
    assert result["specimens"]["loss"]["manifest_index"] == 262
    assert result["gate"]["registered_block"] is False
