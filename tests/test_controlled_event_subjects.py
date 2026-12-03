"""Checks for contrasted subject labels, raw addresses and paired ledger joins."""

from collections import Counter
import gzip
from hashlib import sha256
import json

import pytest

from scripts.etym import audit_controlled_subjects as audit


def conllu(rows):
    lines = ["# sent_id = tiny"]
    for word, pos, governor, relation, deps in rows:
        lines.append(
            "\t".join(
                map(str, (word, "w", "_", pos, "_", "_", governor, relation, deps, "_"))
            )
        )
    return ("\n".join(lines) + "\n").encode()


@pytest.fixture
def page():
    return conllu(
        [
            ("1-2", "_", "_", "_", "_"),
            (1, "PRON", 2, "nsubj", "2:nsubj|3:nsubj:xsubj|4:nsubj:pass:xsubj"),
            (2, "VERB", 0, "root", "0:root"),
            ("2.1", "PRON", "_", "_", "3:nsubj|4:nsubj:pass"),
            (3, "VERB", 2, "xcomp", "2:xcomp"),
            (4, "VERB", 2, "xcomp", "2:xcomp"),
            (5, "AUX", 4, "aux:pass", "4:aux:pass"),
        ]
    )


def test_independent_extractor_overt_indices_voice_and_absence(page):
    main, active, passive = list(audit.raw_heads(page))
    assert main[:7] == (1, 0, 5, False, False, None, [])
    assert active[:7] == (2, 5, 5, False, False, 0, ["nsubj:xsubj"])
    assert passive[:7] == (3, 5, 5, True, False, 0, ["nsubj:pass:xsubj"])


@pytest.mark.parametrize(
    "edges,passive,availability,outcome,flags",
    [
        ([], False, "unavailable", "unavailable", []),
        ([], False, "complete", "no_edge", []),
        ([(3, "nsubj")], False, "complete", "self_only", ["self_edge"]),
        ([(1, "nsubj"), (1, "nsubj:xsubj")], False, "complete", "unique", []),
        ([(1, "nsubj:pass:xsubj")], True, "complete", "unique", []),
        (
            [(1, "nsubj"), (2, "nsubj:xsubj")],
            False,
            "complete",
            "multiple",
            ["multiple_candidate_heads"],
        ),
        (
            [(1, "nsubj"), (2, "nsubj:pass:xsubj")],
            False,
            "complete",
            "voice_conflict",
            ["multiple_candidate_heads", "voice_conflict"],
        ),
        (
            [(1, "nsubj:xsubj"), (1, "nsubj:pass")],
            True,
            "complete",
            "voice_conflict",
            ["voice_conflict"],
        ),
    ],
)
def test_audit_categories(edges, passive, availability, outcome, flags):
    status, found, _ = audit.classify(edges, 3, passive, availability)
    assert status == outcome
    assert {key for key, value in found.items() if value} == set(flags)


def test_edge_direction_integer_governor_and_relation():
    fields = [
        [
            "1",
            "3:nsubj:xsubj|3:nsubj:xsubj|13:nsubj|3:csubj|3:nsubjacent|3.1:nsubj",
            "_",
        ]
    ]
    assert audit.subject_edges(fields) == {3: {(1, "nsubj:xsubj")}, 13: {(1, "nsubj")}}


def test_complete_raw_recount_checks_membership_and_indices(page, monkeypatch):
    loc = dict(
        source="GUM/train/tiny",
        file="GUM/train.conllu",
        offset=17,
        length=len(page),
        sha256=sha256(page).hexdigest(),
        ink_sha256="a" * 64,
        words=5,
        predicates=[1, 2, 3],
    )
    monkeypatch.setattr(audit, "accepted_pages", lambda *_: [("train", loc, page)])
    rows = [
        audit.overlay_row(loc, 2, 0, ["nsubj:xsubj"], False, "xcomp"),
        audit.overlay_row(loc, 3, 0, ["nsubj:pass:xsubj"], True, "xcomp"),
    ]
    assert audit.recount({}, {}, iter(rows))[0] == {loc["file"]: 2}
    for wrong in (
        rows[:1],
        rows * 2,
        rows[::-1],
        [dict(rows[0], head_index=1), rows[1]],
        [rows[0], dict(rows[1], block_sha256="bad")],
    ):
        with pytest.raises(ValueError):
            audit.recount({}, {}, iter(wrong))


def test_joins_both_labels_role_position_and_primary_address():
    row = dict(
        split="EWT",
        source="EWT/EWT/tiny#4",
        verb=3,
        n=5,
        passive=True,
        inherited=False,
        roles=[dict(pred=0, gold=0), dict(pred=1, gold=5)],
    )
    args = ("EWT", row["source"], 3, 5, True, False, 0, 5)
    assert audit.ledger_predictions(row, *args) == 1
    for wrong in (
        dict(row, source="EWT/EWT/tiny#3"),
        dict(row, n=6),
        dict(row, roles=[dict(pred=0, gold=5), dict(pred=1, gold=5)]),
        dict(row, roles=[dict(pred=0, gold=0), dict(pred=6, gold=5)]),
    ):
        with pytest.raises(ValueError):
            audit.ledger_predictions(wrong, *args)


def test_published_training_heads_load_without_private_data():
    coverage = audit.read(audit.OUT / "coverage.json")
    rows = list(audit.training_heads())
    counts = Counter(row["file"] for row in rows)
    assert len(rows) == len({r["case_id"] for r in rows}) == coverage["training_unique"]
    for name, info in coverage["sources"].items():
        if info["split"] == "train":
            assert counts[name] == coverage["independent_raw_unique_by_file"][name]
        else:
            assert name not in counts
    for r in rows:
        assert r["case_id"] == f"{r['source']}#{r['predicate_id']}"
        assert (
            0 <= r["head_index"] < r["words"]
            and r["head_index"] != r["predicate_index"]
        )
        assert r["head_id"] == r["head_index"] + 1
        assert r["predicate_id"] == r["predicate_index"] + 1


def test_loader_rejects_changed_bytes_and_held_source(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUT", tmp_path)
    with gzip.open(tmp_path / audit.OVERLAY, "wt") as f:
        f.write(json.dumps({"source": "EWT/EWT/held"}) + "\n")
    meta = dict(
        protocol_sha256=audit.PROTOCOL_HASH,
        preparation_sha256=audit.PREP_HASH,
        overlay_sha256="bad",
    )
    audit.save(tmp_path / "coverage.json", meta)
    with pytest.raises(ValueError, match="binding"):
        next(audit.training_heads())
    meta["overlay_sha256"] = audit.sha(tmp_path / audit.OVERLAY)
    audit.save(tmp_path / "coverage.json", meta)
    with pytest.raises(ValueError, match="Non-training"):
        next(audit.training_heads())


def test_frozen_held_tables_and_links():
    coverage = audit.read(audit.OUT / "coverage.json")
    held = audit.read(audit.OUT / "held_readers.json")
    assert held["coverage_sha256"] == audit.sha(audit.OUT / "coverage.json")
    assert held["held_rows_sha256"] == coverage["held_rows_sha256"]
    assert held["overlay_sha256"] == coverage["overlay_sha256"]
    assert held["counts"]["all"]["n"] == coverage["held_unique"]
    for panel in held["counts"].values():
        table = panel["geometry_by_ink"]
        assert {k: sum(v.values()) for k, v in table.items()} == panel["by_arm"][
            "geometry"
        ]
        assert {
            k: sum(row[k] for row in table.values()) for k in audit.CHOICES
        } == panel["by_arm"]["ink"]
        assert sum(panel["by_arm"]["ink"].values()) == panel["n"]
    for keys in (("EWT", "GUM", "PUD"), ("actor", "undergoer")):
        for arm in audit.ARMS:
            pooled = sum(
                (Counter(held["counts"][k]["by_arm"][arm]) for k in keys), Counter()
            )
            assert pooled == Counter(held["counts"]["all"]["by_arm"][arm])
