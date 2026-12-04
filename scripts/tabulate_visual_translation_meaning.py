"""Describe stopped meaning by the genuine optical student's within-domain rank."""

import argparse
from collections import Counter
import gzip
import json

from scripts import reserve_visual_sentence_translation as reserve
from scripts.assess_visual_usage import encode, hashfile, save


def tabulate(result_sha):
    base = reserve.OUT
    result = json.loads(reserve.checked(base / "result.json", result_sha))
    score_bytes = reserve.checked(base / "scores.jsonl.gz", result["files"]["scores.jsonl.gz"])
    scores = {r["id"]: r for r in map(json.loads, gzip.decompress(score_bytes).splitlines())}
    roster = json.loads(reserve.checked(base / "reservation.json", result["files"]["reservation.json"]))
    ids = [r["id"] for r in roster["panel"]]
    out = {}
    for role in ("primary", "secondary"):
        path = f"review/{role}/joined.json"
        original = json.loads(reserve.checked(base / path, result["files"][path]))
        whole = {(r["id"], r["arm"]): r["whole"] for r in original}
        counts = {}
        for label, top in (("rank_1", True), ("rank_2_to_128", False)):
            rows = [i for i in ids if (scores[i]["ranks"]["genuine"]["rank"] == 1) == top]
            free = {i for i in rows if whole[i, "genuine_free"]}
            hybrid = {i for i in rows if whole[i, "hybrid"]}
            counts[label] = dict(
                sources=len(rows),
                domains=dict(Counter(scores[i]["domain"] for i in rows)),
                genuine_free=len(free),
                hybrid=len(hybrid),
                either=len(free | hybrid),
                both=len(free & hybrid),
            )
        modes = ("genuine_free", "hybrid", "nearest", "lexical")
        counts["any_of_four"] = sum(any(whole[i, mode] for mode in modes) for i in ids)
        counts["all_four_missed"] = len(ids) - counts["any_of_four"]
        membership = {}
        for mode in ("genuine_free", "hybrid"):
            by_wording = {}
            for name, present in (("FIT_verbatim", True), ("outside_FIT", False)):
                rows = [i for i in ids if scores[i]["arms"][mode]["verbatim_fit"] == present]
                by_wording[name] = dict(outputs=len(rows), whole=sum(whole[i, mode] for i in rows))
            membership[mode] = by_wording
        counts["training_wording"] = membership
        out[role] = counts
    receipt = dict(
        result_sha256=result_sha,
        score_ledger_sha256=result["files"]["scores.jsonl.gz"],
        sources=len(ids),
        ballots=result["ballots"],
        readers=out,
        endpoint="descriptive stopped meaning conditioned on genuine rank",
    )
    path = base.parent / "visual_sentence_translation_rank_meaning.json"
    save(path, encode(receipt))
    print(hashfile(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result-sha256", required=True)
    tabulate(p.parse_args().result_sha256)
