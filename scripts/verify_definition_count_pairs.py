"""Independently verify the same-affix assignment ledger without running a model."""

from collections import Counter
from fractions import Fraction
from itertools import groupby
from io import BytesIO
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data

PAIRS = data.NATIVE.with_name("definition_count_pairs")
LOSS = data.NATIVE.with_name("definition_count_loss")
OUT = data.NATIVE.with_name("definition_count_loss_recount") / "pairs.json"
PAIR_PIN = "61f1f242f6b8756b35819887614260cc810496ad81d3fc19d07949b0816a8a02"
LOSS_PIN = "9f7f3e96dbe618fbbdb06d3b0b6e75fecb46c245828994a5a8e767c62c026c1a"
NATIVE_PIN = "7bdd4afd0c5eab766ed27f679e669ed440912a966348326329e37e88bd82d2dd"
INTACT = ("ordered", "bag", "plain")
MODES = (*INTACT, "exchanged")
STRATA = ("all", "overlap_ties", "zero_overlap")
OUTCOMES = ("correct", "tied", "incorrect")


def build_roster(sources):
    with sqlite3.connect(":memory:") as db:
        db.execute(
            "CREATE TABLE pool(id TEXT PRIMARY KEY, affix TEXT, family TEXT, rank TEXT)"
        )
        db.executemany(
            "INSERT INTO pool VALUES (?,?,?,?)",
            (
                (
                    r["id"],
                    r["affix"],
                    r["group"],
                    old.digest(("definition-count-match-v1|" + r["id"]).encode()),
                )
                for r in sources
            ),
        )
        pairs = []
        for (affix,) in db.execute(
            "SELECT DISTINCT affix FROM pool ORDER BY affix"
        ).fetchall():
            while True:
                # The least-ranked first member with a legal companion, then the least-ranked companion.
                pair = db.execute(
                    """SELECT a.id,b.id FROM pool a JOIN pool b
                                   ON b.affix=a.affix AND b.family<>a.family
                                   WHERE a.affix=? ORDER BY a.rank,a.id,b.rank,b.id LIMIT 1""",
                    (affix,),
                ).fetchone()
                if pair is None:
                    break
                pairs.append(pair)
                db.executemany("DELETE FROM pool WHERE id=?", [(x,) for x in pair])
        unmatched = [v[0] for v in db.execute("SELECT id FROM pool ORDER BY id")]
    old.check(
        len(set(x for p in pairs for x in p)) + len(unmatched) == len(sources),
        "Lost or reused source",
    )
    return pairs, unmatched


def tile_words(raw):
    """Split each pictured line on paper-only cells; compare complete native word strips."""
    with Image.open(BytesIO(raw)) as im:
        old.check(
            im.mode == "L" and im.height % 24 == 0 and im.width % 16 == 0,
            "Unexpected source layout",
        )
        a = np.asarray(im)
    out = []
    for row in np.vsplit(a, len(a) // 24):
        cells = row.reshape(24, -1, 16)
        filled = (cells != 255).any(axis=(0, 2))
        words = []
        for visible, group in groupby(enumerate(filled), key=lambda item: item[1]):
            if visible:
                indices = [item[0] for item in group]
                words.append(
                    old.digest(
                        row[:, 16 * indices[0] : 16 * (indices[-1] + 1)].tobytes()
                    )
                )
        out.append(words)
    return out


def label(difference, tolerance):
    if abs(difference) <= tolerance:
        return "tied"
    return "correct" if difference > 0 else "incorrect"


def split_recount(split, reports, primary):
    sources = list(data.sources(split))
    by_id = {r["id"]: r for r in sources}
    refs = {r["id"]: r["definitions"][0] for r in data.references(split, NATIVE_PIN)}
    old.check(set(refs) == set(by_id), "Wrong internal first-sense inventory")
    pairs, unmatched = build_roster(sources)
    counters = {s: {a: Counter() for a in (*MODES, "overlap")} for s in STRATA}
    affine, heads, families = set(), set(), set()
    equal_bases = equal_meanings = 0
    max_margin = {m: 0.0 for m in MODES}
    max_diagonal = {m: 0.0 for m in INTACT}
    swap_same_donor = 0
    max_same_swap = 0.0
    min_distance = None
    for pair in pairs:
        row = next(reports)
        old.check(
            row["split"] == split and row["ids"] == list(pair),
            "Changed full pair order or source IDs",
        )
        src = [by_id[x] for x in pair]
        targets = [refs[x] for x in pair]
        observed_groups = [r["group"] for r in src]
        observed_heads = [r["head"] for r in src]
        affix = src[0]["affix"]
        old.check(
            row["groups"] == observed_groups
            and len(set(observed_groups)) == 2
            and row["heads"] == observed_heads
            and affix == src[1]["affix"] == row["affix"],
            "Wrong pair provenance",
        )
        same_meaning = targets[0] == targets[1]
        same_base = src[0]["base"] == src[1]["base"]
        old.check(
            (same_meaning, same_base) == (row["equal_meaning"], row["equal_base"]),
            "Wrong equality flags",
        )
        equal_bases += same_base
        equal_meanings += same_meaning
        affine.add(affix)
        heads.update(observed_heads)
        families.update(observed_groups)
        vocab = []
        target_words = []
        for i, record in enumerate(src):
            source_png = ink.source(*(record[k] for k in ink.FIELDS))
            answer_png = ink.answer(targets[i])
            one = primary[(split, pair[i])]
            old.check(
                record["source"]
                == row["sources"][i]
                == old.digest(source_png)
                == one["source"]
                and one["group"] == record["group"]
                and row["targets"][i]
                == old.digest(answer_png)
                == one["senses"][0]["target"],
                "Changed pictured source or first sense",
            )
            head, base, _, gloss = tile_words(source_png)
            old.check(
                len(head) == len(base) == 1, "Expected single pictured head and base"
            )
            vocab.append(set(head + base + gloss))
            (words,) = tile_words(answer_png)
            old.check(len(words) > 0, "Empty reference")
            target_words.append(words)
        hits = [[sum(w in v for w in ws) for ws in target_words] for v in vocab]
        a, b = map(len, target_words)
        overlap = Fraction(
            (hits[0][0] - hits[1][0]) * b + (hits[1][1] - hits[0][1]) * a, a * b
        )
        zero = sum(map(sum, hits)) == 0
        old.check(
            row["zero_overlap"] == zero
            and Fraction(row["overlap_difference"]) == overlap,
            "Wrong native lexical overlap",
        )
        labels = {"overlap": label(overlap, 0)}
        old.check(set(row["scores"]) == set(MODES), "Incomplete model matrices")
        for arm in MODES:
            matrix = row["scores"][arm]["bits"]
            old.check(
                len(matrix) == 2
                and all(
                    len(v) == 2 and all(math.isfinite(x) and x > 0 for x in v)
                    for v in matrix
                ),
                "Bad 2-by-2 cost matrix",
            )
            gap = math.fsum((matrix[1][0], matrix[0][1], -matrix[0][0], -matrix[1][1]))
            reported_gap = row["scores"][arm]["correct_assignment_saves_bits"]
            max_margin[arm] = max(max_margin[arm], abs(gap - reported_gap))
            old.check(
                math.isclose(gap, reported_gap, abs_tol=1e-10, rel_tol=1e-12),
                "Assignment-cost mismatch",
            )
            labels[arm] = label(gap, 1e-9)
            for i, sid in enumerate(pair):
                record = primary[(split, sid)]
                if arm == "exchanged" and record["donor_id"] != pair[1 - i]:
                    continue
                delta = abs(matrix[i][i] - record["senses"][0]["bits"][arm])
                if arm == "exchanged":
                    swap_same_donor += 1
                    max_same_swap = max(max_same_swap, delta)
                else:
                    max_diagonal[arm] = max(max_diagonal[arm], delta)
                old.check(delta <= 1e-10, "Separately frozen first-sense cost mismatch")
            distance = abs(abs(gap) - 1e-9)
            min_distance = (
                distance if min_distance is None else min(min_distance, distance)
            )
        old.check(labels == row["outcomes"], "Wrong pair outcome")
        for s, included in zip(STRATA, (True, overlap == 0, zero), strict=True):
            if included:
                for arm, outcome in labels.items():
                    counters[s][arm][outcome] += 1
    totals = {}
    for stratum, arms in counters.items():
        totals[stratum] = {}
        for arm, count in arms.items():
            n = sum(count.values())
            totals[stratum][arm] = {
                **{k: count[k] for k in OUTCOMES},
                "half_tie_accuracy": (count["correct"] + count["tied"] / 2) / n
                if n
                else None,
            }
    reproduced = dict(
        pairs=len(pairs),
        unmatched=len(unmatched),
        affixes=len(affine),
        heads=len(heads),
        families=len(families),
        identical_targets=equal_meanings,
        identical_base=equal_bases,
        **totals,
    )
    return dict(
        recount=reproduced,
        matched_source_rows=2 * len(pairs),
        intact_diagonals_checked=6 * len(pairs),
        exchanged_diagonals_with_same_primary_donor=swap_same_donor,
        max_abs_same_donor_exchanged_diagonal_bits=max_same_swap
        if swap_same_donor
        else None,
        max_abs_intact_diagonal_bits=max_diagonal,
        max_abs_cost_margin_drift=max_margin,
        min_distance_to_tie_boundary_bits=min_distance,
        unmatched_sorted_ids_sha256=old.digest("\n".join(unmatched).encode()),
    )


def run():
    paired = old.read(PAIRS / "result.json", PAIR_PIN)
    primary = old.read(LOSS / "result.json", LOSS_PIN)
    old.check(
        paired["native_sha256"] == primary["native_sha256"] == NATIVE_PIN,
        "Wrong source release",
    )
    old.check(
        old.sha(old.ROOT / "scripts/compare_definition_count_pairs.py")
        == paired["code_sha256"]
        and old.sha(old.ROOT / "references/definition_count_pairing_protocol.md")
        == paired["protocol_sha256"],
        "Wrong pair code or protocol",
    )
    main = {}
    for r in old.records(LOSS / "rows.jsonl.gz", primary["ledger_sha256"]):
        k = (r["split"], r["id"])
        old.check(k not in main, "Duplicate primary row")
        main[k] = r
    ledger = iter(old.records(PAIRS / "pairs.jsonl.gz", paired["ledger_sha256"]))
    results = {}
    for split in data.SPLITS:
        result = split_recount(split, ledger, main)
        old.check(
            result["recount"] == paired["splits"][split],
            "Published split summary mismatch",
        )
        results[split] = result
    old.check(next(ledger, None) is None, "Surplus pair records")
    receipt = dict(
        native_sha256=NATIVE_PIN,
        data_sha256=data.PREPARATION_SHA256,
        pairing_result_sha256=PAIR_PIN,
        pair_ledger_sha256=paired["ledger_sha256"],
        primary_result_sha256=LOSS_PIN,
        primary_ledger_sha256=primary["ledger_sha256"],
        verification_code_sha256=old.sha(Path(__file__)),
        splits=results,
        scope="Internal old-FIT splits. Source and first-sense images reconstructed. All assignments recounted from the sealed four-cell matrices; separately frozen intact diagonal costs verified. Pair-swapped and full-split exchanged donors differ in general.",
    )
    raw = (json.dumps(receipt, indent=2) + "\n").encode()
    if OUT.exists():
        old.check(OUT.read_bytes() == raw, "Existing independent receipt differs")
    else:
        OUT.write_bytes(raw)
    print(old.digest(raw))


if __name__ == "__main__":
    run()
