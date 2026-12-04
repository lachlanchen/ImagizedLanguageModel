"""Recount stored openings from original Xu IDs and meanings from masked ballot IDs."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.assess_seal_radical_outputs import ARMS, NATIVE, OUT, PRIVATE, SPLITS
from scripts.assess_seal_gloss_meanings import ROLES
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import shuowen_codh_source as codh
from scripts.reserve_visual_derivative_assessment import file_sha, read_rows
from scripts.score_derivative_heads import verified


def run(result_pin):
    result = verified(OUT / "result.json", result_pin)
    numeric = read(OUT / "numerical.json")
    require(
        file_sha(NATIVE / "freeze.json") == numeric["native"] == result["native"],
        "Wrong native freeze",
    )
    rows = {r["id"]: r for r in read_rows(OUT / "exact.jsonl.gz")}
    corpus = {r["id"]: r for r in codh.sources()}
    book = {r["id"]: r for r in codh.xu_entries()}
    primary_ledger = {
        (v["reviewer"], v["id"], v["arm"]): v
        for v in read_rows(OUT / "judgments.jsonl.gz")
    }
    checks = Counter()
    for split in SPLITS:
        agg = Counter()
        source_rows = read_rows(NATIVE / (split + ".emissions.jsonl.gz"))
        for r in source_rows:
            scored = rows[r["id"]]
            indices = corpus[r["id"]]["xu_ids"]
            require(len(indices) == 1, "Nonunique primary entry")
            entry = book[indices[0]]
            opening = entry["text"].split("。", 1)[0]
            correct = r["radical_top1"] == entry["radical"]
            require(
                scored["opening"] == opening and scored["radical_correct"] == correct,
                "Wrong original annotation",
            )
            agg["r"] += correct
            for a, rep in r["arms"].items():
                exact = (
                    rep["gloss"].strip().removesuffix("。") == opening
                    and rep["stop"] == "complete"
                )
                agg[a] += exact
                require(
                    scored["arms"][a]["exact"] == exact, "Changed exact wording grade"
                )
                checks["complete_clause_instances"] += 1
            checks["radical_predictions"] += 1
        require(
            agg["r"] == numeric["splits"][split]["top1_radical"]
            and all(
                agg[a] == numeric["splits"][split]["arms"][a]["exact"] for a in ARMS
            ),
            "Wrong exact counts",
        )
        panel = sorted(
            (r for r in source_rows if rows[r["id"]]["ordinal"] is not None),
            key=lambda r: r["group"].encode(),
        )
        for role in ROLES:
            packet = read(PRIVATE / role / "packet.json")
            ballot = read(OUT / (role + ".ballot.json"))
            require(
                file_sha(PRIVATE / role / "packet.json") == ballot["packet_sha256"],
                "Wrong packet",
            )
            by_id = {v["id"]: v for v in ballot["votes"]}
            votes = {
                (c["source"], c["answer"]): by_id[c["id"]] for c in packet["cards"]
            }
            mat = []
            for r in panel:
                whole = []
                for a in ARMS:
                    reply = r["arms"][a]
                    v = votes[r["source"], reply["gloss"]]
                    grade = primary_ledger[role, r["id"], a]
                    hit = (
                        bool(reply["gloss"].strip())
                        and reply["stop"] == "complete"
                        and v["fidelity"] == "whole"
                    )
                    require(
                        grade["stopped_whole"] == hit
                        and grade["fidelity"] == v["fidelity"]
                        and grade["card"] == v["id"],
                        "Detached ballot",
                    )
                    whole.append(hit)
                mat.append(whole)
            mat = np.asarray(mat, dtype=int)
            summary = result["reviewers"][role]["splits"][split]
            draws = np.random.Generator(np.random.PCG64(20261219)).integers(
                len(panel), size=(10000, len(panel))
            )
            for i, j in combinations(range(len(ARMS)), 2):
                d = mat[:, i] - mat[:, j]
                b = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
                cmp = summary["paired"][ARMS[i] + "__" + ARMS[j]]
                require(
                    int((d > 0).sum()) == cmp["gain"]
                    and int((d < 0).sum()) == cmp["loss"]
                    and np.array_equal(b, cmp["interval"]),
                    "Paired distribution differs",
                )
                checks["intervals"] += 1
            require(
                all(
                    int(mat[:, i].sum()) == summary["arms"][a]["stopped_whole"]
                    for i, a in enumerate(ARMS)
                ),
                "Wrong whole accuracy",
            )
            checks["meaning_votes"] += int(mat.size)
    receipt = OUT / "recount.json"
    save(
        receipt,
        encode(
            dict(
                result=result_pin,
                native=numeric["native"],
                checked=checks,
                code=file_sha(Path(__file__)),
            )
        ),
    )
    print(file_sha(receipt), checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result")
    run(p.parse_args().result)
