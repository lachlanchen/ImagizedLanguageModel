"""Constructed pages exercise partial supervision, free writing, restoration and the PNG CLI."""

from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pytest
from PIL import Image

from ilm.visual_lm import opening_choice as oc
from ilm.visual_lm.natural_reason import picture
from scripts.read_event_arguments import clauses
from scripts import write_visual_opening_choice as cli


def tile(i):
    return i.to_bytes(1024, "big")


A, B, C, D, E, F, G, H, IT, HE, DOT = map(tile, range(1, 12))
BANK = ((), (IT,), (HE, B))


def test_partial_cut_resume_and_overlaps():
    words = (A, B, C, D, E, F, G, H)
    counts = Counter(dict.fromkeys(oc._COUNTERS, 0))
    bank = {(B, C): 1, (IT,): 2}

    def labelled(left, right):
        return oc._label(words, (left, right), DOT, bank, counts)

    assert labelled((B, DOT), (F, G, H)) is None
    assert labelled((A, B, DOT), (IT,))[0] == (2, -1, -1, -1)
    assert labelled((A, B, DOT), (IT, H))[0] == (2, -1, -1, -1)
    assert labelled((A, B, DOT), (F, G, H)) == ((2, 5, -1, -1), -1, True)
    assert labelled((A, B, DOT), (B, C, F, G, H)) == ((2, 5, 1, 3), 1, False)
    assert labelled((A, B, DOT), (A, F, G, H)) == ((2, 5, 0, 1), -1, False)
    assert labelled((A, B, DOT), (IT, F, G, H)) == ((2, 5, -1, -1), 2, False)
    assert labelled((A, B, DOT), (HE, G, F, G, H)) == ((2, 5, -1, -1), -1, False)
    assert counts["sufficient_resume"] == 5
    assert all(
        counts[k] == 1
        for k in (
            "empty",
            "neither",
            "both",
            "copy_only",
            "bank_only",
            "no_legal_suffix",
            "insufficient_suffix",
        )
    )


def test_longest_suffix_precludes_shorter_bank_match():
    # A candidate bank phrase ends in the gap word D. That word belongs to the
    # longest matching suffix, leaving only HE to supervise the opening decision.
    words = A, B, C, D, F, G, H, DOT
    counts = Counter()
    plan, idx, empty = oc._label(
        words, (words[:3] + (DOT,), (HE, D, F, G, H, DOT)), DOT, {(HE, D): 1}, counts
    )
    assert (plan, idx, empty) == ((3, 3, -1, -1), -1, False)
    assert counts["neither"] == 1


class Corpus:
    def __init__(self):
        self.used = False

    def __iter__(self):
        if self.used:
            raise AssertionError("Reopened the training stream")
        self.used = True
        for i in range(20, 60):
            # Opening depends on the source around the boundary. The two copy
            # words change with the page; bank choices include an entire phrase.
            who = (tile(i), tile(100 + i))
            for gap, opening in ((C, (IT,)), (D, (HE, B)), (E, who)):
                words = who + (A, gap, F, G, H, DOT)
                yield (i, words, (words[:3] + (DOT,), opening + words[4:]))


@pytest.fixture(scope="module")
def writer():
    return oc.OpeningChoiceWriter.fit(Corpus(), period=DOT, bank=BANK)


@pytest.mark.parametrize(
    "cue,expected",
    [(C, (IT,)), (D, (HE, B)), (E, None)],
    ids=["one-word-bank", "two-word-bank", "source-copy"],
)
def test_source_conditioned_bank_and_unseen_multiword_copy(writer, cue, expected):
    novel = tile(300), tile(400)
    words = novel + (A, cue, F, G, H, DOT)
    opening = novel if expected is None else expected
    decision = writer.plan(words)
    assert decision["action"] == ("copy" if expected is None else "bank")
    assert writer.write(words) == (words[:3] + (DOT,), opening + words[4:])
    ablated = writer.write(words, bank=False)
    plan = writer.plan(words, bank=False)
    assert (plan["cut"], plan["resume"]) == (decision["cut"], decision["resume"])
    if expected is None:
        assert ablated == writer.write(words)
        assert ablated[1][0] is words[0] and ablated[1][1] is words[1]
    else:
        assert plan["action"] != "bank" and ablated != writer.write(words)
    assert writer.metadata["pointer_rows"] == {
        "cut": 120,
        "resume": 120,
        "start": 40,
        "end": 40,
    }
    assert writer.metadata["supervision"]["empty"] == 0


def test_equal_surface_pooling_and_original_masses(monkeypatch, writer):
    # Copy mass .55 splits between two different addresses of the same bitmap.
    # Bank mass .3 supports the same output. The strongest single witness is bank.
    words = (IT, IT, C, D, F, G, H)

    def pointer(head, page, lo, stop, anchors):
        if len(anchors) == 2:
            return np.array([0.5, 0.5, 0.0])
        p = np.zeros(stop - lo)
        p[0] = 1.0
        return p

    monkeypatch.setattr(oc, "_pointer", pointer)
    votes = np.array([0.15, 0, 0.55, 0, 0.3, 0])

    def choose(enabled):
        return writer._choose(words, None, dict(cut=2, resume=3), votes, enabled)

    assert choose(True)["action"] == "bank" and choose(True)[
        "opening_mass"
    ] == pytest.approx(0.85)
    assert choose(False)["action"] == "copy" and choose(False)[
        "opening_mass"
    ] == pytest.approx(0.55)
    votes[:] = [0.5, 0, 0.09, 0, 0.41, 0]
    assert choose(False)["reason"] == "unsupported_opening"


def test_identity_and_authentic_empty_are_distinct():
    words = (A, B, C, D, E)
    unknown = (("fixture", words, ((H, DOT), (F, G, H))),)
    writer = oc.OpeningChoiceWriter.fit(unknown, period=DOT, bank=BANK)
    assert writer.write(words) == (words,)
    assert writer.plan(words)["reason"] == "no_resume_supervision"
    assert writer.write((A,)) == ((A,),)
    writer = oc.OpeningChoiceWriter.fit(
        [(1, words, ((A, DOT), (C, D, E)))] * 20, period=DOT, bank=BANK
    )
    assert writer.metadata["supervision"]["empty"] == 20
    assert writer.plan(words, bank=False)["action"] == "empty"
    assert writer.write(words, bank=False) == ((A, DOT), (C, D, E))


def test_native_cli_and_restored_decisions(tmp_path, writer):
    path = tmp_path / "model.pkl"
    writer.save(path)
    restored = oc.OpeningChoiceWriter.load(path)
    words = (tile(350), tile(450), A, C, F, G, H, DOT)
    src = tmp_path / "source.png"
    picture(words, columns=4).save(src)
    for bank in (True, False):
        assert restored.plan(words, bank=bank) == writer.plan(words, bank=bank)
        out = tmp_path / f"answer-{bank}.png"
        cmd = [str(src), str(out), "--model", str(path)]
        if not bank:
            cmd.append("--no-bank")
        cli.main(cmd)
        with Image.open(out) as page:
            assert tuple(clauses(page)) == writer.write(words, bank=bank)
        with pytest.raises(FileExistsError):
            cli.main(cmd)
    assert restored.metadata == writer.metadata
    json.dumps(restored.plan(words), allow_nan=False)


def test_bank_receipt_integrity(tmp_path):
    bank = oc.load_opening_bank()
    receipt = json.loads(oc.BANK_PATH.read_bytes())
    assert len(bank) == 256 and bank[0] == ()
    assert [[sha256(w).hexdigest() for w in g] for g in bank] == [
        r["words_sha256"] for r in receipt["entries"]
    ]
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        oc.load_opening_bank(bad)
    with pytest.raises(ValueError, match="distinct"):
        oc.OpeningChoiceWriter.fit([], period=DOT, bank=((), ()))
