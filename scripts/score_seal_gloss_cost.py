"""Join sealed literal readings and measured costs on the same original crops."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "references/evidence"
NATIVE = BASE / "shuowen_seal_gloss"
QWEN = BASE / "seal_gloss_qwen"
ASSESS = BASE / "shuowen_seal_gloss_assessment"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def check_file(path, pin):
    if sha(path) != pin:
        raise ValueError(f"Changed file {path}")


def checked(directory, pin):
    index = directory / "freeze.json"
    check_file(index, pin)
    r = json.loads(index.read_bytes())
    for name, expected in r["files"].items():
        check_file(directory / name, expected)
    return r


def rows(path):
    with gzip.open(path, "rt") as reader:
        return list(map(json.loads, reader))


def interval(differences):
    vector = np.array(differences, dtype=float)
    draws = np.random.default_rng(20261204).choice(vector, size=(10000, len(vector)), replace=True)
    return np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()


def literal(s):
    return s.strip().removesuffix("。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("native","qwen","scores"):
        parser.add_argument("--"+kind+"-sha", required=True)
    args = parser.parse_args()
    native = checked(NATIVE, args.native_sha)
    qwen = checked(QWEN, args.qwen_sha)
    ledger = ASSESS / "scores.jsonl.gz"
    check_file(ledger, args.scores_sha)
    gold = {r["id"]:r for r in rows(ledger)}
    wire = json.loads((QWEN/"responses.json").read_bytes())["cases"]
    stats = json.loads((QWEN/"cost.json").read_bytes())
    costs = {r["id"]:r for r in stats["cases"]}
    kinds = ("open_learned","open_optical","open_pixel","closed_learned")
    work = []
    with ZipFile(QWEN/"raw.zip") as original:
        for split in ("dev","test"):
            pool = rows(NATIVE/f"{split}.emissions.jsonl.gz")
            def rank(row):
                key = "seal-gloss-qwen-v1|" + split + "|" + row["id"]
                return sha256(key.encode()).hexdigest(), row["id"]
            eligible = []
            groups = set()
            for row in sorted(pool, key=rank):
                if row["group"] not in groups:
                    eligible.append(row)
                    groups.add(row["group"])
                    if len(eligible) == 24:
                        break
            chosen = [r for r in wire if r["split"] == split]
            if len(chosen) != 24 or [r["id"] for r in eligible] != [r["id"] for r in chosen]:
                raise ValueError("Independently selected panel differs")
            for n, q in zip(eligible, chosen):
                ref = gold[n["id"]]
                if not n["source"] == ref["source"] == q["source"] or ref["group"] != n["group"]:
                    raise ValueError("Unmatched optical source")
                answer = original.read(q["utf8_member"]).decode("utf-8")
                if answer != q["text"]:
                    raise ValueError("Original answer mismatch")
                work.append(dict(id=n["id"], split=split, group=n["group"], source=n["source"],
                                 target=ref["gloss"], text=answer, stop=q["stop"],
                                 qwen=bool(q["stop"] == "eos" and literal(answer) == ref["gloss"]),
                                 native_seconds=n["seconds"], http_seconds=costs[n["id"]]["http_seconds"],
                                 **{k:n["arms"][k]["gloss"] == ref["gloss"] for k in kinds}))
    result = dict(bindings=dict(native=args.native_sha,qwen=args.qwen_sha,scores=args.scores_sha),
                  scope="Exact edition opening, repeated across different apparatus; no semantic equivalence grading",
                  cohorts={}, times={}, reader_restore_seconds=native["reader_load_seconds"])
    for split in ("dev","test","pooled"):
        rr = [r for r in work if split == "pooled" or r["split"] == split]
        values = {}
        for k in kinds:
            delta = [int(r[k])-int(r["qwen"]) for r in rr]
            values[k] = dict(correct=sum(r[k] for r in rr), native_only=delta.count(1),qwen_only=delta.count(-1),
                             both=sum(r[k] and r["qwen"] for r in rr),neither=sum(not r[k] and not r["qwen"] for r in rr),
                             difference=float(np.mean(delta)), interval=interval(delta))
        result["cohorts"][split] = dict(n=len(rr), qwen=sum(r["qwen"] for r in rr),
                                         stops=dict(Counter(r["stop"] for r in rr)), comparisons=values)
    for label, rr in (("all",work),("after_first",work[1:])):
        observed = [r["http_seconds"] for r in rr if r["http_seconds"] is not None]
        result["times"][label] = dict(n=len(rr), http_observed=len(observed), http=sum(observed),
                                      native=sum(r["native_seconds"] for r in rr))
    dest = BASE / "seal_gloss_cost"
    dest.mkdir(exist_ok=False)
    (dest/"pairs.jsonl.gz").write_bytes(gzip.compress(b"".join(
        (json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode() for r in work),mtime=0))
    result["pairs_sha256"] = sha(dest/"pairs.jsonl.gz")
    (dest/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result["cohorts"],ensure_ascii=False))


if __name__ == "__main__":
    main()
