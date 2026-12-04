"""Second count from the public edition/prediction ledger; one vote per native piece."""
from collections import Counter, defaultdict
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path("references/evidence/oracle_account_assessment")
ARMS = ("context","optical","bag","reverse")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recount(pin):
    path = BASE / "result.json"
    assert digest(path) == pin
    result = json.loads(path.read_bytes())
    # Compare against the separately prepared project transcription in its original group order.
    corpus_path = Path("datasets/ilm_etym/zh/oracle_corpus.jsonl.gz")
    tested_pieces = set()
    with gzip.open(corpus_path, "rt") as corpus:
        indexed = {p["piece"]:p["groups"] for p in map(json.loads,corpus)}
    all_counts = {}
    for split, tables in result["splits"].items():
        ledger = BASE / (split+".judgments.jsonl.gz")
        assert digest(ledger) == result["files"][ledger.name]
        with gzip.open(ledger,"rt") as fp:
            rows = list(map(json.loads, fp))
        all_counts[split] = {}
        for view, table in tables.items():
            positions, lines = Counter(), Counter()
            by_piece = defaultdict(Counter)
            pairs = {m:Counter() for m in ARMS[1:]}
            ms = Counter()
            whole_pairs = {m:Counter() for m in ARMS[1:]}
            for r in rows:
                if r["view"] != view:
                    continue
                g = r["edition"]
                piece, group = r["id"].split("/")
                checked = [c["label"] or None for c in indexed[piece][int(group)]["signs"]]
                assert g == checked
                tested_pieces.add(piece)
                meth = r["methods"]
                eligible = {j for j,(l,p) in enumerate(zip(g,r["pictured"],strict=True)) if l and p}
                items = {m:{i for i in eligible if meth[m]["ids"][i]==g[i]} for m in ARMS}
                if eligible:
                    dest = by_piece[r["piece"]]
                    dest["sites"] += len(eligible)
                    for m, hits in items.items():
                        dest[m] += len(hits)
                        positions[m] += len(hits)
                for m, hits in items.items():
                    lines[m] += int(all(r["pictured"]) and bool(all(g)) and meth[m]["ids"]==g)
                    ms[m] += sum(meth[m]["edition_mass"][i] for i in eligible)
                    if m == "context":
                        continue
                    a = items["context"]
                    pairs[m].update(both=len(a & hits),context_only=len(a-hits),control_only=len(hits-a),
                                    neither=len(eligible-(hits|a)))
                    if len(eligible) == len(g):
                        c = (len(a)==len(g),len(hits)==len(g))
                        lab = {(True,True):"both",(True,False):"context_only",(False,True):"control_only",(False,False):"neither"}
                        whole_pairs[m][lab[c]] += 1
            for m in ARMS:
                t = table["methods"][m]
                assert positions[m] == t["correct"] and lines[m] == t["whole_fully_pictured"]
                assert abs(ms[m]-t["p_sum"]) < 1e-7
            total = sum(v["sites"] for v in by_piece.values())
            assert total == table["counts"]["eligible"]
            ids = sorted(by_piece)
            intervals = {}
            for m in ARMS[1:]:
                delta = [(by_piece[k]["context"]-by_piece[k][m])/by_piece[k]["sites"] for k in ids]
                x = np.asarray(delta)
                rng = np.random.Generator(np.random.PCG64(20261205))
                samples = []
                for _ in range(100):
                    idx = rng.integers(0,len(ids),(100,len(ids)))
                    samples.extend(np.mean(x[idx],axis=1))
                lo,hi = np.percentile(samples,[2.5,97.5]); comp=table["context_minus"][m]
                assert abs(comp["mean"]-np.mean(x))<1e-12 and np.allclose(comp["ci95"],[lo,hi],atol=1e-12,rtol=0)
                intervals[m]=[lo,hi]
            all_counts[split][view]=dict(pieces=len(ids), sites=total, correct=dict(positions),
                whole_pictured_labelled=dict(lines), paired_sites=pairs, paired_whole_lines=whole_pairs,intervals=intervals)
    passed=all(all_counts["huadong"][v]["intervals"][m][0]>0 for v in tables for m in ("bag","optical"))
    assert passed==result["passed"]
    (BASE/"recount.json").write_text(json.dumps(dict(result_sha256=pin,script_sha256=digest(Path(__file__)),
            transcription_sha256=digest(corpus_path),transcription_pieces=len(tested_pieces),passed=passed,counts=all_counts),indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result_sha256")
    recount(parser.parse_args().result_sha256)
