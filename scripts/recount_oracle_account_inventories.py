"""Compare order-free sign inventories of the twelve strictly linked HYZ accounts."""
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

CORPUS = Path("datasets/ilm_etym/zh/oracle_corpus.jsonl.gz")
LINES = Path("references/evidence/oracle_semantic_sources/strict_lines.jsonl.gz")


def recount():
    with gzip.open(CORPUS, "rt") as source:
        corpus = {r["piece"]:r["groups"] for r in map(json.loads, source)}
    with gzip.open(LINES, "rt") as source:
        lines = list(map(json.loads, source))
    addressed = []
    for row in lines:
        group = corpus[row["id"]][row["group_index"]]
        if group["kind"] != row["group_category"]:
            raise ValueError("Source-group address mismatch")
        addressed.append((row["id"], [s["label"] for s in group["signs"]]))
    pairs = list(combinations(addressed, 2))
    return dict(inputs={str(p):sha256(p.read_bytes()).hexdigest() for p in (CORPUS,LINES)},
                accounts=len(addressed),pieces=len({x[0] for x in addressed}),pairs=len(pairs),
                same_piece=sum(a[0]==b[0] for a,b in pairs),
                same_sequence=sum(a[1]==b[1] for a,b in pairs),
                same_multiset=sum(Counter(a[1])==Counter(b[1]) for a,b in pairs),
                same_set=sum(set(a[1])==set(b[1]) for a,b in pairs))


if __name__ == "__main__":
    print(json.dumps(recount(),indent=2))
