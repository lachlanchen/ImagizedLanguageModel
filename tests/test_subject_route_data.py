"""Exercise the public reader, source exclusions and independent route audit."""

import gzip
from hashlib import sha256
import json

import pytest

from scripts.etym import prepare_subject_routes as data


def fields(*tokens):
    # (UPOS, one-based basic head, relation[, explicit passive]).
    return [
        [
            str(i),
            f"word{i}",
            "_",
            pos,
            "_",
            "Voice=Pass" if flags else "_",
            str(head),
            rel,
            "_",
            "_",
        ]
        for i, (pos, head, rel, *flags) in enumerate(tokens, 1)
    ]


def test_roles_follow_each_voice_and_use_the_immediate_governor():
    page = fields(
        ("NOUN", 2, "nsubj"),
        ("VERB", 0, "root"),
        ("VERB", 2, "conj", True),
        ("VERB", 3, "conj"),
        ("VERB", 3, "conj", True),
        ("VERB", 2, "conj"),
        ("VERB", 3, "conj"),
        ("NOUN", 7, "nsubj"),
    )
    cases, _ = data.primary.arguments(page)
    expected = [
        (8, None, None, "not_inherited"),
        (1, 0, 1, "route"),
        (2, 1, 0, "route"),
        (2, 1, 1, "route"),
        (1, 0, 0, "route"),
        (8, None, None, "not_inherited"),
    ]
    assert list(data.routes(page, cases)) == expected
    words = (bytes(1024),) * len(page)
    samples = [(f"page#{c[0]+1}", words, *c, *r[:3]) for c, r in zip(cases, expected)]
    assert data.audit_page(page, cases, iter(samples), "page", words) == (
        [],
        {"not_inherited": 2, "route": 4},
    )
    # The grandparent agrees on the gold word, but is not a valid immediate donor.
    samples[2] = (*samples[2][:7], 1, 0, 0)
    with pytest.raises(ValueError, match="immediate donor"):
        data.audit_page(page, cases, iter(samples), "page", words)
    bad_child = (2, 8, 7, True, True)
    with pytest.raises(ValueError, match="gold subjects disagree"):
        list(data.routes(page, [cases[0], bad_child]))


def test_ineligible_donor_keeps_inherited_label_and_uses_direct():
    # The intermediate verb has two objects, so only its child and parent qualify.
    page = fields(
        ("NOUN", 2, "nsubj"),
        ("VERB", 0, "root"),
        ("VERB", 2, "conj"),
        ("NOUN", 3, "obj"),
        ("NOUN", 3, "obj"),
        ("VERB", 3, "conj"),
    )
    cases, skipped = data.primary.arguments(page)
    assert skipped == {"multiple_objects": 1}
    assert cases == [(1, 0, 6, False, False), (5, 0, 6, False, True)]
    choices = list(data.routes(page, cases))
    assert choices == [
        (6, None, None, "not_inherited"),
        (6, None, None, "immediate_donor_ineligible"),
    ]
    words = (bytes(1024),) * 6
    events = [(f"x#{c[0]+1}", words, *c, *r[:3]) for c, r in zip(cases, choices)]
    assert data.audit_page(page, cases, iter(events), "x", words) == (
        [5],
        {"not_inherited": 1, "immediate_donor_ineligible": 1},
    )


def test_held_panel_excludes_all_primary_and_earlier_test_ink(tmp_path, monkeypatch):
    def render(form):
        return sha256(form.casefold().encode()).digest() * 32

    def write_source(name, nouns, *, eligible=True):
        blocks = []
        for idx, noun in enumerate(nouns):
            rows = fields(
                ("NOUN", 2, "nsubj"),
                ("VERB" if eligible else "NOUN", 0, "root"),
                ("VERB" if eligible else "NOUN", 2, "conj"),
            )
            rows[0][1] = noun
            blocks.append(
                f"# sent_id = id{idx}\n"
                + "".join("\t".join(r) + "\n" for r in rows)
                + "\n"
            )
        (tmp_path / name).write_text("".join(blocks))

    monkeypatch.setattr(data.primary, "RAW", tmp_path)
    monkeypatch.setattr(data.primary, "PUBLIC", tmp_path)
    monkeypatch.setattr(data, "DATA", tmp_path)
    with data.packed(tmp_path / data.primary.LOCATORS):
        pass
    old = ("EWTtrain", "GUMtrain", "EWTdev", "GUMdev", "PUDtest")
    for name in old:
        write_source(name, [name], eligible=name != "PUDtest")
    page_hash = data.ink_hasher(render)
    banned, coverage = data.primary_inks(old, page_hash)
    assert set(banned.values()) == set(old)
    assert all(
        c == {"seen": 1, "first_occurrence": 1, "renderable": 1}
        for c in coverage.values()
    )
    files = {
        old[0]: dict(corpus="EWT", split="train"),
        old[1]: dict(corpus="GUM", split="train"),
    }
    for split, nouns in (
        ("EWT", [*old, "TEST-ONLY", "test-only"]),
        ("GUM", ["test-only", "gum-only"]),
    ):
        name = split + "test"
        write_source(name, nouns)
        files[name] = dict(corpus=split, split=split)
    stats = data.prepare(tmp_path, files, banned, page_hash, render)
    assert stats["EWTtest"]["sentences"] == {
        "seen": 7,
        "kept": 1,
        "duplicate_in_EWTtest": 1,
        **{"duplicate_in_" + name: 1 for name in old},
    }
    assert stats["GUMtest"]["predicates"] == {
        "seen": 4,
        "kept": 2,
        "duplicate_in_EWTtest": 2,
    }
    with gzip.open(tmp_path / data.LOCATORS) as stream:
        locs = list(map(json.loads, stream))
    assert len(locs) == 4
    assert all(
        set(loc)
        == {
            "source",
            "file",
            "offset",
            "length",
            "sha256",
            "ink_sha256",
            "words",
            "predicates",
            "immediate_donor_ineligible",
        }
        for loc in locs
    )
    for split in ("train", "EWT"):
        (tmp_path / f"{split}.zip").unlink()
        (tmp_path / f"{split}.routes.jsonl.gz").unlink()
    observed = list(data.samples("GUM"))
    page = tuple(map(render, ("gum-only", "word2", "word3")))
    assert observed == [
        ("GUM/test/id1#2", page, 1, 0, 3, False, False, 3, None, None),
        ("GUM/test/id1#3", page, 2, 0, 3, False, True, 1, 0, 0),
    ]
    with pytest.raises(ValueError, match="Unknown"):
        list(data.samples("PUD"))
    with data.packed(tmp_path / "GUM.routes.jsonl.gz") as overlay:
        overlay.write(data.line(["wrong", 3, None, None]))
    with pytest.raises(ValueError, match="Misaligned"):
        list(data.samples("GUM"))
