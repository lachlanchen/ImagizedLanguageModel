"""Recount the sealed internal definition scores and exclude targets seen as TRAIN clues."""

import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data

SCORE = data.NATIVE.with_name("definition_count_loss")
OUT = data.NATIVE.with_name("definition_count_loss_recount")
NATIVE_SHA = "7bdd4afd0c5eab766ed27f679e669ed440912a966348326329e37e88bd82d2dd"
ARMS = ("ordered", "bag", "exchanged", "plain")
SEEDS = {"dev": 20261214, "test": 20261215}


@lru_cache(maxsize=4096)
def target_geometry(text):
    png = ink.answer(text)
    with Image.open(BytesIO(png)) as page:
        old.check(
            page.mode == "L" and page.height == 24 and page.width % 16 == 0,
            "Target geometry",
        )
        cells = page.width // 16
        visible = (np.asarray(page).reshape(24, cells, 16) != 255).any(axis=(0, 2))
    old.check(
        visible.tolist() == [c != " " for c in text], "Changed visible word boundaries"
    )
    starts = visible & np.r_[True, ~visible[:-1]]
    return old.digest(png), cells + 1, int(starts.sum()) + 1


def insert_split(db, split, ledger, train_clues, max_row_drift):
    sources = list(data.sources(split))
    refs = data.references(split, NATIVE_SHA)
    for i, (src, ref) in enumerate(zip(sources, refs, strict=True)):
        row = next(ledger)
        key = src["id"]
        old.check(
            row["split"] == split
            and key == row["id"] == ref["id"]
            and src["group"] == row["group"],
            "Changed source, family or reference order",
        )
        old.check(
            src["source"]
            == row["source"]
            == old.digest(ink.source(*(src[k] for k in ink.FIELDS))),
            "Source PNG mismatch",
        )
        sequence = sources[i + 1 :] + sources[:i]
        donor = next(r for r in sequence if r["group"] != src["group"])
        old.check(row["donor_id"] == donor["id"], "Changed exchanged source")
        senses = ref["definitions"]
        old.check(
            len(senses) == len(set(senses)) and senses, "Invalid reference alternatives"
        )
        event_counts = Counter()
        for ordinal, (text, sense) in enumerate(
            zip(senses, row["senses"], strict=True)
        ):
            target, cells, words = target_geometry(text)
            matched = text in train_clues
            old.check(
                (target, cells, words, matched)
                == (
                    sense["target"],
                    sense["cells_with_eos"],
                    sense["decisions"],
                    sense["training_base_gloss_match"],
                ),
                "Sense, geometry or exposure mismatch",
            )
            bits = sense["bits"]
            old.check(
                set(bits) == set(ARMS)
                and all(math.isfinite(v) and v > 0 for v in bits.values()),
                "Invalid frozen bits",
            )
            values = [bits[m] for m in ARMS]
            db.execute(
                "INSERT INTO sense VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    split,
                    key,
                    src["group"],
                    ordinal,
                    target,
                    cells,
                    words,
                    matched,
                    *values,
                ),
            )
            event_counts.update(cells=cells, words=words)
        old.check(
            (row["cells_with_eos"], row["decisions"])
            == (event_counts["cells"], event_counts["words"]),
            "Wrong whole-row event denominators",
        )
        old.check(set(row["bits"]) == set(ARMS), "Wrong row arms")
        for m in ARMS:
            bits = math.fsum(s["bits"][m] for s in row["senses"])
            delta = abs(bits - row["bits"][m])
            max_row_drift[m] = max(delta, max_row_drift[m])
            old.check(
                math.isclose(bits, row["bits"][m], rel_tol=1e-13, abs_tol=1e-11),
                "Row bit total drift",
            )


def intervals(family_bpc, seed):
    n = len(family_bpc)
    rng = np.random.Generator(np.random.PCG64(seed))
    delta = family_bpc[:, 1:] - family_bpc[:, [0]]
    boot = []
    for _ in range(100):
        draws = rng.integers(0, n, size=(100, n), dtype=np.int32)
        # Multiplicities in a sampled set of family IDs give the bootstrap weights.
        weights = np.stack([np.bincount(ids, minlength=n) for ids in draws])
        boot.append((weights @ delta) / n)
    ordered = np.sort(np.concatenate(boot), axis=0)

    def quantile(p):
        at = (len(ordered) - 1) * p
        lo = int(at)
        return ordered[lo] + (at - lo) * (ordered[lo + 1] - ordered[lo])

    bounds = np.stack([quantile(0.025), quantile(0.975)], axis=1)
    return {
        m: dict(ordered_saves_bpc=float(delta[:, i].mean()), ci95=bounds[i].tolist())
        for i, m in enumerate(ARMS[1:])
    }


def aggregate(db, split, exclude):
    arm_sums = ", ".join(f"sum({m})" for m in ARMS)
    condition = "split=? AND (NOT ? OR clue=0)"
    selection = f"FROM sense WHERE {condition}"
    base = f"SELECT sample,family,sum(cells) AS n,{arm_sums} {selection} GROUP BY sample,family"
    params = (split, exclude)
    total = db.execute(
        f"SELECT count(DISTINCT sample), count(DISTINCT family), count(*), sum(cells), sum(words), {arm_sums} {selection}",
        params,
    ).fetchone()
    # Each surviving row contributes a single ratio. Each family then has weight one.
    by_family = db.execute(
        f"""
        WITH r(sample,family,n,{','.join(ARMS)}) AS ({base})
        SELECT family,{','.join('avg('+m+'/n)' for m in ARMS)}
        FROM r GROUP BY family ORDER BY family
    """,
        params,
    ).fetchall()
    family_bpc = np.array([row[1:] for row in by_family], dtype=np.float64)
    rows, families, senses, cells, words, *bits = total
    old.check(len(by_family) == families, "Family denominator drift")
    return dict(
        rows=rows,
        families=families,
        senses=senses,
        cells_with_eos=cells,
        word_decisions=words,
        arms={
            m: dict(
                bits=bits[i],
                bits_per_cell=bits[i] / cells,
                equal_family_bpc=math.fsum(family_bpc[:, i]) / families,
            )
            for i, m in enumerate(ARMS)
        },
        comparisons=intervals(family_bpc, SEEDS[split]),
    )


def validate(summary, reported):
    diff = Counter()
    for field in ("rows", "families", "senses", "cells_with_eos", "word_decisions"):
        old.check(
            summary[field] == reported[field], "Published denominator mismatch " + field
        )

    def compare(key, a, b):
        diff[key] = max(diff[key], abs(a - b))
        old.check(
            math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-11),
            "Published estimate mismatch " + key,
        )

    for arm in ARMS:
        for field, v in summary["arms"][arm].items():
            compare(field, v, reported["arms"][arm][field])
    for arm, cmp in summary["comparisons"].items():
        their = reported["comparisons"][arm]
        compare("paired_mean", cmp["ordered_saves_bpc"], their["ordered_saves_bpc"])
        for a, b in zip(cmp["ci95"], their["ci95"], strict=True):
            compare("ci95", a, b)
    return dict(diff)


def gate(scope):
    return all(
        c["ci95"][0] > 0 for s in data.SPLITS for c in scope[s]["comparisons"].values()
    )


def run(pin):
    result = old.read(SCORE / "result.json", pin)
    native = old.read(data.NATIVE / "freeze.json", NATIVE_SHA)
    old.check(
        result["native_sha256"] == NATIVE_SHA
        and result["fit_sha256"]
        == native["bindings"][str(data.FIT.relative_to(old.ROOT))],
        "Unauthenticated fit/release",
    )
    old.check(
        old.sha(old.ROOT / "scripts/score_definition_count_loss.py")
        == result["score_code_sha256"],
        "Changed scorer source",
    )
    rows = iter(old.records(SCORE / "rows.jsonl.gz", result["ledger_sha256"]))
    train_clues = {r["base_gloss"] for r in data.train()}
    totals, filtered, removed, drift = {}, {}, {}, {}
    max_row = Counter()
    with sqlite3.connect(":memory:") as db:
        db.execute("""CREATE TABLE sense(split TEXT, sample TEXT, family TEXT, ordinal INTEGER,
                   target TEXT, cells INTEGER, words INTEGER, clue INTEGER,
                   ordered REAL, bag REAL, exchanged REAL, plain REAL, PRIMARY KEY(split,sample,ordinal))""")
        for split in data.SPLITS:
            insert_split(db, split, rows, train_clues, max_row)
            totals[split] = aggregate(db, split, False)
            filtered[split] = aggregate(db, split, True)
            removed[split] = {
                k: totals[split][k] - filtered[split][k]
                for k in (
                    "rows",
                    "families",
                    "senses",
                    "cells_with_eos",
                    "word_decisions",
                )
            }
            removed[split]["distinct_targets"] = db.execute(
                "SELECT count(DISTINCT target) FROM sense WHERE split=? AND clue=1",
                (split,),
            ).fetchone()[0]
            drift[split] = validate(totals[split], result["splits"][split])
        old.check(next(rows, None) is None, "Unexpected extra score rows")
    old.check(gate(totals) == result["passed"], "Published gate mismatch")
    out = dict(
        score_sha256=pin,
        ledger_sha256=result["ledger_sha256"],
        native_sha256=NATIVE_SHA,
        data_sha256=data.PREPARATION_SHA256,
        implementation_sha256=old.sha(Path(__file__)),
        distinct_training_base_clues=len(train_clues),
        full=totals,
        full_gate=gate(totals),
        excluded_train_clue_senses=removed,
        without_training_base_clues=filtered,
        sensitivity_gate=gate(filtered),
        max_absolute_row_bits_drift=dict(max_row),
        max_absolute_published_statistic_drift=drift,
        scope="Internal original-FIT subdivisions. Native input/target addresses and denominators checked. Frozen per-sense bits are the inputs to this independent statistical recount.",
    )
    if OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=OUT.parent) as td:
        stage = Path(td) / "release"
        stage.mkdir()
        (stage / "result.json").write_text(json.dumps(out, indent=2) + "\n")
        stage.rename(OUT)
    print(old.sha(OUT / "result.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score-sha", required=True)
    run(p.parse_args().score_sha)
