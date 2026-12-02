"""Synthetic UD cases and split/archive checks. No released treebank is opened."""

from collections import Counter
import gzip
from hashlib import sha256
import json

import pytest

from scripts.etym import prepare_event_arguments as data


def fields(*tokens):
    return [
        [str(i), form, "_", pos, xpos, feats, str(head), rel, "_", "_"]
        for i, (form, pos, head, rel, xpos, feats) in enumerate(tokens, 1)
    ]


def tok(form, pos, head, rel, xpos="_", feats="_"):
    return form, pos, head, rel, xpos, feats


def test_subject_across_voices_and_shared_passive():
    # Mira was paid, stayed and promoted. Both conjuncts attach to paid.
    sentence = fields(
        tok("Mira", "PROPN", 3, "nsubj:pass"),
        tok("was", "AUX", 3, "aux:pass"),
        tok("paid", "VERB", 0, "root", "VBN"),
        tok("stayed", "VERB", 3, "conj", "VBD"),
        tok("promoted", "VERB", 3, "conj", "VBN"),
    )
    assert data.arguments(sentence) == (
        [(2, 5, 0, True, False), (3, 0, 5, False, True), (4, 5, 0, True, True)],
        {},
    )


def test_aux_own_subject_and_direct_passive_take_precedence():
    sentence = fields(
        tok("I", "PRON", 2, "nsubj"),
        tok("fell", "VERB", 0, "root", "VBD", "Voice=Pass"),
        tok("have", "AUX", 4, "aux"),
        tok("gone", "VERB", 2, "conj", "VBN"),
        tok("she", "PRON", 6, "nsubj"),
        tok("won", "VERB", 2, "conj", "VBN"),
        tok("was", "AUX", 8, "aux:pass"),
        tok("seen", "VERB", 4, "conj", "VBN"),
    )
    assert data.arguments(sentence) == (
        [
            (1, 8, 0, True, False),
            (3, 0, 8, False, True),
            (5, 4, 8, False, False),
            (7, 8, 0, True, True),
        ],
        {},
    )


def test_explicit_by_agent_and_unrelated_by_phrase():
    sentence = fields(
        tok("sent", "VERB", 0, "root", "VBN", "Voice=Pass"),
        tok("by", "ADP", 3, "case"),
        tok("Jo", "PROPN", 1, "obl:agent"),
        tok("by", "ADP", 5, "case"),
        tok("noon", "NOUN", 1, "obl"),
    )
    assert data.arguments(sentence) == ([(0, 2, 5, True, False)], {})
    sentence[1][1] = "near"
    assert data.arguments(sentence) == ([(0, 5, 5, True, False)], {})


@pytest.mark.parametrize(
    "rel,reason", [("expl", "expletive"), ("nsubj", "multiple_subjects")]
)
def test_direct_and_inherited_subject_ambiguity(rel, reason):
    sentence = fields(
        tok("one", "PRON", 3, "nsubj"),
        tok("two", "PRON", 3, rel),
        tok("rose", "VERB", 0, "root"),
        tok("fell", "VERB", 3, "conj"),
        tok("Jo", "PROPN", 6, "nsubj"),
        tok("sat", "VERB", 3, "conj"),
    )
    assert data.arguments(sentence) == (
        [(5, 4, 6, False, False)],
        {"direct_" + reason: 1, "inherited_" + reason: 1},
    )


def test_multiple_agents_objects_and_clausal_subjects():
    sentence = fields(
        tok("was", "AUX", 2, "aux:pass"),
        tok("met", "VERB", 0, "root"),
        tok("by", "ADP", 4, "case"),
        tok("A", "PROPN", 2, "obl:agent"),
        tok("by", "ADP", 6, "case"),
        tok("B", "PROPN", 2, "obl:agent"),
        tok("saw", "VERB", 2, "conj"),
        tok("A", "PROPN", 7, "obj"),
        tok("B", "PROPN", 7, "obj"),
        tok("running", "VERB", 11, "csubj"),
        tok("hurts", "VERB", 2, "conj"),
    )
    assert data.arguments(sentence) == (
        [(9, 11, 11, False, False), (10, 11, 11, False, False)],
        {"multiple_objects": 1, "multiple_by_agents": 1},
    )


def test_active_argument_heads_and_clausal_subject_block_inheritance():
    sentence = fields(
        tok("Jo", "PROPN", 2, "nsubj"),
        tok("saw", "VERB", 0, "root"),
        tok("it", "PRON", 2, "obj"),
        tok("singing", "VERB", 5, "csubj"),
        tok("helped", "VERB", 2, "conj"),
    )
    assert data.arguments(sentence) == (
        [(1, 0, 2, False, False), (3, 5, 5, False, False), (4, 5, 5, False, False)],
        {},
    )


def test_archive_source_roundtrip_and_deduplication(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    stage = tmp_path / "native"
    stage.mkdir()
    monkeypatch.setattr(data, "RAW", raw)
    monkeypatch.setattr(data, "DATA", stage)

    def block(sid, noun):
        rows = fields(
            tok(noun, "NOUN", 2, "nsubj"),
            tok("races", "VERB", 0, "root"),
            tok("wins", "VERB", 2, "conj"),
        )
        return (
            f"# sent_id = {sid}\n" + "\n".join("\t".join(f) for f in rows) + "\n\n"
        ).encode()

    manifest = {}
    for corpus, split, nouns in [
        ("EWT", "train", ["one", "ONE"]),
        ("GUM", "train", ["two"]),
        ("EWT", "EWT", ["one", "three"]),
        ("GUM", "GUM", ["three", "four"]),
        ("PUD", "PUD", ["four", "five"]),
    ]:
        name = f"{corpus}-{split}"
        (raw / name).write_bytes(
            b"".join(block(str(i), noun) for i, noun in enumerate(nouns))
        )
        manifest[name] = dict(corpus=corpus, split=split)

    def render(s):
        return sha256(s.lower().encode()).digest() * 32

    stats = data.prepare(stage, manifest, render)
    assert stats["EWT-train"]["sentences"] == {
        "seen": 2,
        "kept": 1,
        "duplicate_in_train": 1,
    }
    assert stats["PUD-PUD"]["predicates"] == {
        "seen": 4,
        "kept": 2,
        "duplicate_in_GUM": 2,
    }
    assert stats["EWT-EWT"]["labels"] == Counter(
        active=2, inherited_subject=1, actor_present=2, undergoer_missing=2
    )
    report = dict(
        sources=manifest,
        by_source=stats,
        locators_sha256=data.sha(stage / data.LOCATORS),
        archives_sha256={s: data.sha(stage / f"{s}.zip") for s in data.SPLITS},
    )
    assert data.verify(manifest, report, stage, stage / data.LOCATORS, render) == (
        5,
        10,
    )
    with pytest.raises(ValueError, match="Changed train archive"):
        changed = dict(
            report, archives_sha256=dict(report["archives_sha256"], train="0" * 64)
        )
        data.verify(manifest, changed, stage, stage / data.LOCATORS, render)
    locs = list(map(json.loads, gzip.open(stage / data.LOCATORS)))
    assert set(locs[0]) == {
        "source",
        "file",
        "offset",
        "length",
        "sha256",
        "ink_sha256",
        "words",
        "predicates",
    }
    for split in ("EWT", "GUM", "PUD"):
        (stage / f"{split}.zip").unlink()
    cases = list(data.samples("train"))
    assert len(cases) == 4
    assert cases[0] == (
        "EWT/train/0#2",
        tuple(map(render, ["one", "races", "wins"])),
        1,
        0,
        3,
        False,
        False,
    )
    assert cases[1][0] == "EWT/train/0#3"
    assert cases[1][1] is cases[0][1]
    with pytest.raises(ValueError, match="Unknown"):
        list(data.samples("dev"))
