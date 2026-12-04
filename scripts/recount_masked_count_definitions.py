"""Independently recover both readers' family outcomes from original source/answer PNG IDs."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from scripts.assess_masked_count_definitions import ARMS, NATIVE, OUT, PRIVATE, ROLES
from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_masked_count_assessment import ROOT
from scripts.reserve_visual_derivative_assessment import file_sha, read_rows, SPLITS


def recount(pin):
    require(file_sha(OUT / "result.json") == pin, "Changed results")
    r = read(OUT / "result.json")
    require(file_sha(NATIVE / "freeze.json") == r["native"], "Different native release")
    raw = read_rows(NATIVE / "emissions.jsonl.gz")
    require(
        file_sha(NATIVE / "emissions.jsonl.gz")
        == read(NATIVE / "freeze.json")["files"]["emissions.jsonl.gz"],
        "Different native PNG addresses",
    )
    elig = read(ROOT / "availability.json")
    pool = {c["id"] for c in elig["cases"] if c["available"]}
    summaries = {}
    visible_grades = {}
    reveal_order = {}
    for split in SPLITS:
        reveal_order[split] = {}
        for scope in ("enrolled", "verified"):
            cases = [
                c
                for c in raw
                if c["split"] == split and (scope == "enrolled" or c["id"] in pool)
            ]
            changed_order = 0
            changed_answer = 0
            for case in cases:
                adaptive = case["arms"]["infill"]
                left = case["arms"]["left"]
                different = [s["position"] for s in adaptive["trace"]] != [
                    s["position"] for s in left["trace"]
                ]
                changed_order += different
                changed_answer += adaptive["png"] != left["png"]
                require(
                    different or adaptive["png"] == left["png"],
                    "Identical reveal order produced different answers",
                )
            reveal_order[split][scope] = dict(
                families=len(cases),
                changed_order=changed_order,
                changed_answer=changed_answer,
            )
    unassessed = len(raw) - len(pool)
    for role in ROLES:
        folder = PRIVATE / role
        path = folder / "ballot.json"
        require(
            file_sha(path) == r["reviewers"][role]["ballot"], "Changed original ballot"
        )
        ballot = read(path)
        require(
            file_sha(folder / "packet.json") == ballot["packet_sha256"],
            "Wrong original cards",
        )
        cards = read(folder / "packet.json")["cards"]
        votes = {v["id"]: v["fidelity"] for v in ballot["votes"]}
        labels = {(c["source_png"], c["answer_png"]): votes[c["id"]] for c in cards}
        require(
            len(labels) == len(votes) == len(cards), "Repeated eligible visible reply"
        )
        seen = set()
        summaries[role] = {}
        visible_grades[role] = {}
        for s in SPLITS:
            subset = sorted(
                (c for c in raw if c["split"] == s and c["id"] in pool),
                key=lambda c: c["group"].encode(),
            )
            summary = r["reviewers"][role]["splits"][s]
            expected = summary["verified"]
            require(len(subset) == expected, "Wrong denominator")
            matrix = []
            categories = {a: Counter() for a in ARMS}
            for c in subset:
                row = []
                for a in ARMS:
                    o = c["arms"][a]
                    key = (c["source"], o["png"])
                    seen.add(key)
                    categories[a][labels[key]] += 1
                    row.append(
                        int(
                            bool(o["text"])
                            and labels[key] == "whole"
                            and (
                                (a == "autoregressive" and o["stop"] == "eos")
                                or (
                                    a != "autoregressive"
                                    and o["stop"] == "length_complete"
                                )
                            )
                        )
                    )
                matrix.append(row)
            mat = np.array(matrix)
            counts = {a: int(n) for a, n in zip(ARMS, mat.sum(axis=0))}
            require(
                all(counts[a] == summary["arms"][a]["stopped_whole"] for a in ARMS),
                "Whole counts disagree",
            )
            summaries[role][s] = counts
            require(
                all(categories[a] == summary["arms"][a]["visible"] for a in ARMS),
                "Visible categories disagree",
            )
            visible_grades[role][s] = categories
            ix = np.random.Generator(np.random.PCG64(20261216)).integers(
                len(subset), size=(10000, len(subset))
            )
            for j, a in enumerate(ARMS[1:], 1):
                delta = mat[:, 0] - mat[:, j]
                dist = Counter(delta)
                cmp = summary["paired"][a]
                bounds = np.quantile(delta[ix].mean(axis=1), [0.025, 0.975])
                require(
                    dist[1] == cmp["gain"]
                    and dist[-1] == cmp["loss"]
                    and np.allclose(bounds, cmp["interval"], atol=1e-15, rtol=0),
                    "Paired outcomes disagree",
                )
        require(seen == set(labels), "Extra/missing graded surface")
    rec = dict(
        result=pin,
        enrolled=len(raw),
        verified=len(pool),
        unassessed=unassessed,
        judgments=len(pool) * len(ARMS) * 2,
        whole=summaries,
        visible=visible_grades,
        reveal_order=reveal_order,
        code_sha256=file_sha(Path(__file__)),
    )
    save(OUT / "recount.json", encode(rec))
    print(file_sha(OUT / "recount.json"), summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result_sha256")
    recount(p.parse_args().result_sha256)
