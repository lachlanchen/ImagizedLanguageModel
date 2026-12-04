"""Recount historical meaning votes directly by crop hash and visible Unicode answer."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.assess_seal_gloss_meanings import (
    ARMS,
    COST,
    NATIVE,
    OUT,
    PRIVATE,
    ROLES,
    SPLITS,
)
from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_visual_derivative_assessment import file_sha, read_rows
from scripts.score_derivative_heads import verified


def recount(pin):
    result = verified(OUT / "result.json", pin)
    rows = read_rows(COST / "pairs.jsonl.gz")
    given = read_rows(OUT / "judgments.jsonl.gz")
    joined = {(v["reviewer"], v["id"], v["arm"]): v for v in given}
    require(len(joined) == len(given) == 384, "Unexpected restored votes")
    checked = Counter()
    for split in SPLITS:
        originals = {
            r["id"]: r for r in read_rows(NATIVE / (split + ".emissions.jsonl.gz"))
        }
        cases = sorted(
            (r for r in rows if r["split"] == split), key=lambda r: r["group"].encode()
        )
        for role in ROLES:
            packet = read(PRIVATE / role / "packet.json")
            ballot = read(OUT / (role + ".ballot.json"))
            ratings = {v["id"]: v["fidelity"] for v in ballot["votes"]}
            visible = {
                (c["source"], c["answer"]): ratings[c["id"]] for c in packet["cards"]
            }
            require(len(visible) == len(ratings), "Duplicate original visible case")
            mat, literal = [], []
            for row in cases:
                flags = []
                for arm in ARMS:
                    out = (
                        row["text"]
                        if arm == "qwen"
                        else originals[row["id"]]["arms"][arm]["gloss"]
                    )
                    grade = visible[row["source"], out]
                    natural = (
                        row["stop"] == "eos"
                        if arm == "qwen"
                        else originals[row["id"]]["status"] == "read"
                    )
                    whole = bool(out.strip()) and natural and grade == "whole"
                    seen = joined[role, row["id"], arm]
                    require(
                        (seen["fidelity"], seen["stopped_whole"], seen["literal"])
                        == (grade, whole, row[arm]),
                        "Original visible ballot join differs",
                    )
                    flags.append(whole)
                mat.append(flags)
                literal.append([row[a] for a in ARMS])
            mat = np.array(mat, dtype=int)
            exact = np.array(literal, dtype=int)
            totals = result["reviewers"][role]["splits"][split]
            for j, a in enumerate(ARMS):
                counts = totals["arms"][a]
                require(
                    counts["stopped_whole"] == int(mat[:, j].sum())
                    and counts["upgrades"] == int((mat[:, j] > exact[:, j]).sum())
                    and counts["downgrades"] == int((mat[:, j] < exact[:, j]).sum()),
                    "Upgrade/downgrade differs",
                )
            indices = np.random.Generator(np.random.PCG64(20261218)).integers(
                len(cases), size=(10000, len(cases))
            )
            for i, j in combinations(range(len(ARMS)), 2):
                delta = mat[:, i] - mat[:, j]
                pairs = Counter(zip(mat[:, i], mat[:, j]))
                measured = totals["paired"][ARMS[i] + "__" + ARMS[j]]
                require(
                    [pairs[1, 1], pairs[1, 0], pairs[0, 1], pairs[0, 0]]
                    == [
                        measured[k]
                        for k in ("both", "first_only", "second_only", "neither")
                    ]
                    and np.array_equal(
                        np.quantile(delta[indices].mean(axis=1), [0.025, 0.975]),
                        measured["interval"],
                    ),
                    "Paired counts or intervals differ",
                )
                checked["paired_intervals"] += 1
            checked["votes"] += mat.size
    path = OUT / "recount.json"
    save(path, encode(dict(result=pin, checked=checked, code=file_sha(Path(__file__)))))
    print(file_sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result")
    recount(p.parse_args().result)
