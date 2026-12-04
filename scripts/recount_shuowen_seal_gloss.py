"""Recount both frozen native cohorts using the publisher coordinate and Xu records."""

from collections import Counter, defaultdict
import csv
import gzip
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.etym import shuowen_seal_gloss_data as d
from scripts.verify_shuowen_seal_gloss_roster import compact_gloss


def main():
    root = d.ROOT / "references/evidence/shuowen_seal_gloss_assessment"
    res = json.loads((root / "result.json").read_bytes())
    d.require(
        d.hash_file(d.NATIVE / "freeze.json") == res["native_sha256"]
        and d.hash_file(d.ROOT / "references/evidence/seal_gloss_qwen/freeze.json")
        == res["qwen_sha256"]
        and d.hash_file(root / "scores.jsonl.gz") == res["ledgers_sha256"],
        "Release changed",
    )
    with ZipFile(d.codh.ARCHIVE) as archive:
        table = csv.DictReader(StringIO(archive.read(d.codh.COORD).decode("utf-8-sig")))
        raw_heads = {}
        for row in table:
            u = row["Unicode"]
            name = f"TE00039/characters/{u}/{u}_{row['Image']}_X{int(row['X']):04d}_Y{int(row['Y']):04d}.jpg"
            raw_heads[name] = chr(int(u[2:], 16))
    by_head = defaultdict(list)
    for entry in map(json.loads, gzip.open(d.codh.XU)):
        by_head[entry["char"]].append(entry)
    line_scores = {
        (v["split"], v["id"]): v for v in d.read_jsonl(root / "scores.jsonl.gz")
    }
    details = {}
    for split in ("dev", "test"):
        tallies = defaultdict(Counter)
        transitions = Counter()
        paired = defaultdict(list)
        comparisons = 0
        for emitted, src in zip(
            d.read_jsonl(d.NATIVE / f"{split}.emissions.jsonl.gz"),
            d.inputs(split),
            strict=True,
        ):
            member = src["id"]
            (target,) = by_head[raw_heads[member]]
            clause = compact_gloss(target["text"])
            score = line_scores[split, member]
            d.require(
                (score["head"], score["gloss"], score["xu_id"])
                == (target["char"], clause, target["id"]),
                "Reference differs",
            )
            success = {}
            for name, arm in emitted["arms"].items():
                same = arm["head"] == target["char"]
                hit = arm["gloss"] == clause
                success[name] = hit
                grade = dict(
                    head=same,
                    gloss=hit,
                    both=same and hit,
                    different_head_gloss=hit and not same,
                )
                d.require(score["arms"][name] == grade, "Row differs")
                tallies[name].update(grade)
                comparisons += 1
            a, b = success["open_learned"], success["open_optical"]
            transitions[("neither", "loss", "gain", "both")[2 * int(a) + int(b)]] += 1
            paired[src["group"]].append(int(a) - int(b))
        published = res["splits"][split]
        diff = [np.mean(v) for v in paired.values()]
        rng = np.random.Generator(np.random.PCG64(20261204))
        bootstrap = [
            np.mean(rng.choice(diff, len(diff), replace=True)) for _ in range(10000)
        ]
        ci = np.percentile(bootstrap, [2.5, 97.5]).tolist()
        d.require(
            tallies == published["counts"]
            and transitions == published["transitions"]
            and np.allclose(ci, published["interval"], rtol=0, atol=1e-14),
            "Aggregate differs",
        )
        details[split] = dict(
            cases=published["n"],
            arm_grades=comparisons,
            paired=transitions,
            interval=ci,
        )
    result = dict(
        assessment=d.hash_file(root / "result.json"),
        score_ledger=d.hash_file(root / "scores.jsonl.gz"),
        script=d.hash_file(Path(__file__)),
        splits=details,
    )
    (root / "recount.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
