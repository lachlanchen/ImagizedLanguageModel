from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts import reserve_visual_ordered_translation as reg
from scripts import review_visual_ordered_translation as review
from scripts import score_visual_ordered_translation as score


def tile(color):
    buf = BytesIO()
    Image.new("L", (32, 32), color).save(buf, format="PNG")
    return buf.getvalue()


def test_reservation_is_independent_of_file_order_and_component_duplicates():
    rows = [
        dict(domain="sample", component=str(i // 2), id=str(i), png_sha256=str(i))
        for i in range(80)
    ]
    selected = reg.select(rows)
    assert selected == reg.select(list(reversed(rows)))
    assert len({r["component"] for r in selected}) == 32
    with pytest.raises(ValueError, match="Fewer than 32"):
        reg.select(rows[:30])


def fixture():
    rows, pixels, cases = [], {}, []
    for i in range(2):
        blob = tile(10 + i)
        key = sha256(blob).hexdigest()
        pixels[key] = reg.ink_keys(blob)
        ident = "s" + str(i)
        row = dict(id=ident, component=ident, domain="sample", png_sha256=key)
        rows.append(row)
        arms = {arm: dict(png=key, length=1, stop="eos") for arm in score.ARMS}
        cases.append(
            dict(id=ident, component=ident, domain="sample", source=key, arms=arms)
        )
    for i, c in enumerate(cases):
        donor = cases[1 - i]
        c["arms"]["exchanged"] = dict(donor["arms"]["ordered"], donor_id=donor["id"])
    return rows, pixels, cases


def test_source_and_exchange_verification():
    rows, pixels, cases = fixture()
    score.verify_cases(cases, pixels, rows)
    cases[0]["arms"]["exchanged"]["donor_id"] = cases[0]["id"]
    with pytest.raises(ValueError, match="exchange"):
        score.verify_cases(cases, pixels, rows)


def test_multiple_references_and_unsupported_oracle_retain_all_rows():
    rows, pixels, cases = fixture()
    original = (tile(10), tile(11))
    refs = [
        SimpleNamespace(
            id=c["id"],
            target_keys=tuple(reg.ink_keys(b) for b in bs),
            original_ids=tuple(range(len(bs))),
            target_pngs=bs,
        )
        for c, bs in zip(cases, (original, original[:1]))
    ]
    calls = []

    class Codec:
        labels = (None, *reg.ink_keys(original[0]))
        scores = np.array(
            [[[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], dtype=np.float32
        )

        def reconstruct(self, b):
            calls.append(b)
            if b == original[0]:
                return dict(
                    logits=self.scores,
                    png=b,
                    stop="eos",
                    admissible=True,
                    unknown_positions=[],
                    length=1,
                )
            return dict(
                logits=self.scores,
                png=original[0],
                stop="eos",
                admissible=False,
                unknown_positions=[0],
                length=1,
            )

    stats = score.totals(
        score.evaluate(
            cases, pixels, refs, lambda r: r.target_pngs, Codec(), set(), {}, {}
        )
    )
    assert stats["attachments"] == 3 and stats["sources"] == 2 and len(calls) == 2
    assert stats["english_exact"] == 2 and stats["english_any"] == 2
    assert (
        stats["both"] == 1
        and stats["english_only"] == 1
        and stats["with_unknown_tiles"] == 1
    )


def test_independent_masks_and_strict_paired_gate():
    _, pixels, cases = fixture()
    source_text = {c["id"]: str(i) for i, c in enumerate(cases)}
    readings = {pixels[c["source"]][0]: [str(i)] for i, c in enumerate(cases)}
    cards, first = review.pack(cases, pixels, source_text, readings, b"one")
    _, second = review.pack(cases, pixels, source_text, readings, b"two")
    assert len(cards) == 4 and len(first) == 4 and first.keys().isdisjoint(second)
    votes = {}
    for c in cases:
        for arm in score.ARMS:
            votes[c["id"], arm] = dict(
                id="a",
                fidelity="supported",
                grammatical="yes",
                complete="yes",
                specific="yes",
                omission="no" if arm == "ordered" else "yes",
                unsupported="no",
                partial="yes",
                ambiguous="no",
            )
    result, _ = review.summarize(cases, votes)
    assert result["passed"] and result["paired"]["hybrid"]["ci95"] == [1, 1]
    for c in cases:
        c["arms"]["ordered"]["stop"] = "cap"
    result, _ = review.summarize(cases, votes)
    assert not result["passed"] and result["paired"]["hybrid"]["all"]["neither"] == 2


def test_codec_reads_entire_latent_stream_without_gold_final_length():
    labels = (None, "x")
    logits = np.array([[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]])
    assert score.replay_codec(logits, labels) == (("x",) * 4, "no_eos")
    logits[0, 2] = [1.0, 0.0]
    assert score.replay_codec(logits, labels) == (("x", "x"), "eos")
    full = np.tile([[[0.0, 1.0]] * 4], (49, 1, 1))
    assert score.replay_codec(full, labels) == (("x",) * 192, "cap")
    full[-1, 0] = [1.0, 0.0]
    assert score.replay_codec(full, labels) == (("x",) * 192, "eos")
