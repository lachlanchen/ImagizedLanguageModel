"""What matching printed fragments does on the frozen requests of references/evidence/word_graph_requests_v1.

The comparator is Codex's, unchanged: ilm/visual_lm/glyph_request_memory.py (runs of one to four cells, weighted by
inverse document frequency across relations, cosine to each stored wording, the four orders averaged, the best stored
wording of a relation taken). A cell is identified by its character, which is what a hash of its picture gives in one
clean typeface. Nothing is fitted and nothing is chosen here: the numbers are a control for any reader trained later.

The memory holds the three training strings of the first comparison and, added to them, the first k wordings of the
frozen pool (k = 0, 2, 4, 8, 16, 24). For each k:

    held       requests given their own relation among all 18, by split and by whether they keep the relation's word
    matched    requests given their own relation among all 18; among the relations their set asks; and sets with every
               member right among the relations the set asks (what a card that asks the set's relations needs)

    python3 scripts/predict_matched_requests.py
"""

import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/word_graph_requests_v1"


class Cell:
    def __init__(self, c):
        self.c = c

    def tobytes(self):
        return self.c.encode("utf-32-le")


def strip(text):
    return [Cell(c) for c in text]


def main():
    spec = importlib.util.spec_from_file_location("grm", ROOT / "ilm/visual_lm/glyph_request_memory.py")
    grm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grm)
    src = (ROOT / "scripts/etym/word_graph.py").read_text()
    start = src.index("PROMPTS = {")
    scope = {}
    exec(src[start:src.index("\n}\n", start) + 3], scope)
    prompts = scope["PROMPTS"]
    data = json.loads((OUT / "requests.json").read_text())
    names = sorted(data["relations"])
    idx = {k: i for i, k in enumerate(names)}
    rows = data["requests"]
    pool = defaultdict(list)
    for r in sorted((r for r in rows if r["part"] == "pool"), key=lambda r: r["rank"]):
        pool[r["relation"]].append(r["text"])
    sets = defaultdict(list)
    for r in rows:
        if r["part"] == "matched":
            sets[r["set"]].append(r)
    res = dict(comparator="ilm/visual_lm/glyph_request_memory.py, equal weights on the four orders", sha256_of_requests_json=json.loads((OUT / "receipt.json").read_text())["sha256_of_requests_json"],
               note="identified = the request's own relation scores highest; ties count as wrong", by_pool_wordings={}, per_set={})
    for k in (0, 2, 4, 8, 16, 24):
        mem = grm.RequestMemory([[strip(t) for t in list(prompts[n][:3]) + pool[n][:k]] for n in names])
        score = {r["text"]: mem.scores(strip(r["text"])).mean(axis=2).max(axis=1) for r in rows if r["part"] != "pool"}

        def right(r, among=None):
            s = score[r["text"]]
            cand = list(range(len(names))) if among is None else sorted(idx[a] for a in among)
            best = max(s[c] for c in cand)
            return bool(s[idx[r["relation"]]] == best and sum(s[c] == best for c in cand) == 1)

        out = dict(held={}, matched={})
        for split in ("development", "test"):
            for own in (True, False):
                grp = [r for r in rows if r["part"] == "held" and r["split"] == split and r["keeps_own_word"] == own]
                out["held"][f"{split}/{'keeps the word' if own else 'avoids the word'}"] = dict(n=len(grp), identified=int(sum(right(r) for r in grp)))
        for split in ("development", "test"):
            for tier in ("slot", "synonym", "scope"):
                mine = {s: m for s, m in sets.items() if m[0]["split"] == split and m[0]["tier"] == tier}
                reqs = [r for m in mine.values() for r in m]
                out["matched"][f"{split}/{tier}"] = dict(
                    sets=len(mine), requests=len(reqs), identified_among_18=int(sum(right(r) for r in reqs)),
                    identified_within_set=int(sum(right(r, {x["relation"] for x in sets[r["set"]]}) for r in reqs)),
                    sets_all_right=int(sum(all(right(r, {x["relation"] for x in m}) for r in m) for m in mine.values())),
                    chance_within_set=round(sum(1 / len({x["relation"] for x in sets[r["set"]]}) for r in reqs), 2))
        res["by_pool_wordings"][str(k)] = out
        if k in (0, 24):
            for s, m in sorted(sets.items()):
                rel = {x["relation"] for x in m}
                res["per_set"].setdefault(s, dict(tier=m[0]["tier"], split=m[0]["split"]))[f"right_within_set_with_{k}_pool_wordings"] = [bool(right(r, rel)) for r in m]
    # How near the members of a set are in print: the share of places an edit touches (the |D| / n of
    # IlmTheory.Requests.uniform_switch_margin) and whether two members are the same words in another order
    # (IlmTheory.Requests.fragments_at_most_one for a bag of words).
    def distance(a, b):
        row = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            prev, row[0] = row[0], i
            for j, cb in enumerate(b, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
        return row[-1]

    words = lambda t: sorted("".join(c if c.isalnum() else " " for c in t.casefold()).split())
    near = defaultdict(list)
    same = Counter()
    pairs = Counter()
    for m in sets.values():
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                if m[i]["relation"] == m[j]["relation"]:
                    continue
                a, b = m[i]["text"], m[j]["text"]
                near[m[0]["tier"]].append(distance(a, b) / max(len(a), len(b)))
                pairs[m[0]["tier"]] += 1
                same[m[0]["tier"]] += int(a.isascii() and words(a) == words(b))
    res["pairs_of_members_asking_different_relations"] = {
        t: dict(pairs=pairs[t], median_share_of_places_edited=round(float(np.median(near[t])), 3), same_words_in_another_order=same[t]) for t in ("slot", "synonym", "scope")}
    (OUT / "fragment_comparator.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    for k, out in res["by_pool_wordings"].items():
        h = out["held"]
        m = out["matched"]
        print(f"k={k:>2}  held test keeps {h['test/keeps the word']['identified']}/{h['test/keeps the word']['n']}  avoids {h['test/avoids the word']['identified']}/{h['test/avoids the word']['n']}   "
              + "   ".join(f"{t}: {m['test/' + t]['identified_within_set']}/{m['test/' + t]['requests']} in set, sets {m['test/' + t]['sets_all_right']}/{m['test/' + t]['sets']}" for t in ("slot", "synonym", "scope")))


if __name__ == "__main__":
    main()
