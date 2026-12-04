"""Recount exact answers by availability of their literal clause in training."""
from collections import Counter
import gzip
import json
from pathlib import Path

from scripts.etym import shuowen_seal_gloss_data as data


NATIVE = "abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d"
SUPPLEMENT = "6602b5f759a304686b74e752857821ad47ac533b6c5a26499cfb5c1c516c1b9f"
EVIDENCE = Path("references/evidence")


def recount():
    fit_clauses = {r["gloss"] for r in data.train()}
    with gzip.open("models/seal_gloss_reader/dictionary.json.gz", "rt") as f:
        gallery = json.load(f)
    open_heads = {r["head"] for r in gallery["rows"]}
    result = {}
    for split in ("dev", "test"):
        targets = data.references(split, freeze_path=EVIDENCE/"shuowen_seal_gloss/freeze.json",
                                  freeze_sha256=NATIVE, supplemental_path=EVIDENCE/"seal_gloss_qwen/freeze.json",
                                  supplemental_sha256=SUPPLEMENT)
        counts = Counter()
        with gzip.open(EVIDENCE/f"shuowen_seal_gloss/{split}.emissions.jsonl.gz", "rt") as f:
            for gold, emitted in zip(targets, map(json.loads, f), strict=True):
                if gold["id"] != emitted["id"]:
                    raise ValueError("Gold/source address mismatch")
                counts["all"] += 1
                new = gold["gloss"] not in fit_clauses
                counts["head_in_open_gallery"] += gold["head"] in open_heads
                counts["clause_absent_from_fit"] += new
                for k, answer in emitted["arms"].items():
                    hit = answer["gloss"] == gold["gloss"]
                    counts[k + "_exact"] += hit
                    counts[k + "_on_absent_fit_clause"] += hit and new
                    counts[k + "_same_clause_different_head"] += hit and answer["head"] != gold["head"]
        result[split] = dict(counts)
    return dict(native_sha256=NATIVE, supplemental_sha256=SUPPLEMENT, cohorts=result)


if __name__ == "__main__":
    print(json.dumps(recount(),indent=2))
