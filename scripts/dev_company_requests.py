"""Quick look: does meaning by company (word vectors from plain text, no labels) identify the relation of a reworded request?"""
import json, math, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
ROOT = Path("/home/user/ImagizedLanguageModel"); sys.path.insert(0, str(ROOT / "scripts"))
import e47_english as e47
text = e47.text_of("train").lower()
words = re.findall(r"[a-z]+", text)
cnt = Counter(words); vocab = [w for w, c in cnt.most_common(40000) if c >= 3]; idx = {w: i for i, w in enumerate(vocab)}
ids = np.array([idx.get(w, -1) for w in words]); n = len(vocab)
rows, cols = [], []
for off in range(1, 6):
    a, b = ids[:-off], ids[off:]; ok = (a >= 0) & (b >= 0)
    rows += [a[ok], b[ok]]; cols += [b[ok], a[ok]]
C = sparse.coo_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
tot = C.sum(); rs = np.asarray(C.sum(1)).ravel(); C = C.tocoo()
pmi = np.log(C.data * tot / (rs[C.row] * rs[C.col])); keep = pmi > 0
P = sparse.coo_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=(n, n)).tocsr()
U, S, _ = svds(P, k=200); V = U * np.sqrt(S); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
src = (ROOT / "scripts/etym/word_graph.py").read_text(encoding="utf-8"); block = src[src.index("PROMPTS={"): src.index("\n}\n", src.index("PROMPTS={")) + 3]; env = {}; exec(block, env); PROMPTS = env["PROMPTS"]
fresh = json.loads((ROOT / "references/evidence/word_graph_v1/fresh_questions.json").read_text())
rel = [r for r in PROMPTS if re.search(r"[a-z]", PROMPTS[r][0])]
train = {r: list(PROMPTS[r][:3]) for r in rel}
df = Counter(w for r in rel for w in set(re.findall(r"[a-z]+", " ".join(train[r]).lower())))
def vec(s):
    ws = [w for w in re.findall(r"[a-z]+", s.lower()) if w in idx]
    if not ws: return np.zeros(V.shape[1])
    v = sum(V[idx[w]] * math.log(1 + len(rel) / (1 + df.get(w, 0))) * math.log(1 + 1e6 / cnt[w]) for w in ws)
    return v / max(np.linalg.norm(v), 1e-9)
T = {r: [vec(s) for s in train[r]] for r in rel}
out = {}
for name, panel in dict(earlier_reserved={r: PROMPTS[r][3] for r in rel}, fresh_1={r: fresh[r][0] for r in rel}, fresh_2={r: fresh[r][1] for r in rel}).items():
    right, wrong = 0, []
    for r in rel:
        q = vec(panel[r]); best = {p: max(float(q @ t) for t in T[p]) for p in rel}; top = max(rel, key=lambda p: best[p])
        right += top == r
        if top != r: wrong.append(f"{r}->{top}")
    out[name] = dict(right=right, of=len(rel), wrong=wrong); print(name, right, "of", len(rel), "| wrong:", ", ".join(wrong))
missing = sorted({w for r in rel for s in list(PROMPTS[r]) + fresh[r] for w in re.findall(r"[a-z]+", s.lower()) if w not in idx}); print("words without a vector:", missing)
json.dump(dict(vocab=n, words=len(words), dims=200, panels=out, words_without_a_vector=missing), open(sys.argv[1], "w"), indent=1)
