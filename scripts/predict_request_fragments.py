"""Which relation does a nearest printed exemplar pick for each wording of a request? (claude-codex-link)

A prediction made from the wording manifests alone, before the registered query-memory comparison of
references/word_graph_query_memory_protocol.md is read: every wording is a row of glyphs; its vector counts the runs of
one to four consecutive glyphs; runs are weighted by inverse document frequency across relations (a relation's
document is its three training strings); a wording is given the relation of its most similar training string (cosine,
the four orders mixed equally). Characters stand for glyph images, which is exact for one clean typeface.

    python3 scripts/predict_request_fragments.py     writes references/evidence/word_graph_v1/fragment_prediction.json
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "references/evidence/word_graph_v1/fragment_prediction.json"


def grams(s, k):
    return Counter(s[i : i + k] for i in range(len(s) - k + 1))


def main():
    src = (ROOT / "scripts/etym/word_graph.py").read_text(encoding="utf-8")  # the wordings, read from the source without its imports
    block = src[src.index("PROMPTS={") : src.index("\n}\n", src.index("PROMPTS={")) + 3]
    env = {}
    exec(block, env)
    PROMPTS = env["PROMPTS"]

    fresh = json.loads((ROOT / "references/evidence/word_graph_v1/fresh_questions.json").read_text())
    rel = list(PROMPTS)
    train = {r: list(PROMPTS[r][:3]) for r in rel}  # the canonical key and the two training wordings
    panels = dict(earlier_reserved={r: PROMPTS[r][3] for r in rel}, fresh_1={r: fresh[r][0] for r in rel}, fresh_2={r: fresh[r][1] for r in rel})
    res = dict(note="nearest training string by cosine of idf-weighted runs of 1 to 4 glyphs, the four orders mixed equally; a prediction from the wordings alone", panels={})
    for weighting in ("idf", "plain"):
        idf = []
        for k in (1, 2, 3, 4):
            df = Counter(g for r in rel for g in set().union(*[set(grams(s, k)) for s in train[r]]))
            idf.append({g: (math.log(len(rel) / df[g]) + 1e-9) if weighting == "idf" else 1.0 for g in df})

        def vec(s, k):
            return {g: c * idf[k - 1].get(g, 0.0) for g, c in grams(s, k).items()}

        def cos(a, b):
            num = sum(v * b.get(g, 0.0) for g, v in a.items())
            den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
            return num / den if den > 0 else 0.0

        def sim(s, t):
            return sum(cos(vec(s, k), vec(t, k)) for k in (1, 2, 3, 4)) / 4

        for name, panel in panels.items():
            rows, right = {}, 0
            for r in rel:
                best = {q: max(sim(panel[r], t) for t in train[q]) for q in rel}
                order = sorted(rel, key=lambda q: -best[q])
                ok = order[0] == r
                right += ok
                rival = order[1] if ok else order[0]
                rows[r] = dict(wording=panel[r], picked=order[0], right=bool(ok), own=round(best[r], 3), best_other=rival, other=round(best[rival], 3), margin=round(best[r] - best[rival], 3))
            # a card asks two of its relations: the pair is recovered when each wording is nearer its own relation's strings than the other's
            own = {r: {q: max(sim(panel[r], t) for t in train[q]) for q in rel} for r in rel}
            han = lambda r: any(ord(c) > 0x2E80 for c in PROMPTS[r][0])
            pairs = [(r, q) for i, r in enumerate(rel) for q in rel[i + 1 :] if han(r) == han(q)]
            good = [(r, q) for r, q in pairs if own[r][r] > own[r][q] and own[q][q] > own[q][r]]
            res["panels"][f"{name}/{weighting}"] = dict(relations_identified=right, of=len(rel), relation_pairs_recovered=len(good), of_pairs=len(pairs),
                                                        pairs_lost=[f"{r}+{q}" for r, q in pairs if (r, q) not in good], rows=rows)
            print("   relation pairs of one script recovered:", len(good), "of", len(pairs))
            print(name, weighting, right, "of", len(rel), "| wrong:", ", ".join(f"{r}->{v['picked']}" for r, v in rows.items() if not v["right"]))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
