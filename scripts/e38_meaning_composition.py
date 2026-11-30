"""E38 (references/meaning_composition_protocol.md): does the sum of two characters'
meaning images predict the meaning image of the two-character word they form?
Counting only; nothing is fitted.

Writes references/evidence/e38_meaning_composition/result.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm.meaning_image import ANCHORS, cooccurrence, unit  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e38_meaning_composition"
MIN_PAIR, MIN_PMI, SEED, BOOT = 100, 3.0, 20261138, 2000


def ppmi(rows, colsum, total):
    """Positive pointwise mutual information of count rows with the anchors."""
    rows = rows.astype(np.float64)
    tot = rows.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2(rows * total / (tot * colsum))
    return np.where(rows > 0, np.maximum(pmi, 0.0), 0.0).astype(np.float32)


def around(s, pos, offsets, col, n_rows, row):
    """For rows `row` (one per position in `pos`): counts of the anchors at pos + each offset."""
    out = np.zeros(n_rows * ANCHORS, np.int64)
    for d in offsets:
        q = pos + d
        ok = (q >= 0) & (q < len(s))
        a = col[s[q[ok]]]
        m = a >= 0
        out += np.bincount(row[ok][m] * ANCHORS + a[m], minlength=n_rows * ANCHORS)
    return out.reshape(n_rows, ANCHORS)


def ranks(composed, words):
    """Rank (0 = first) of each word's own image among all word images, by cosine to its composed image."""
    S = unit(composed) @ unit(words).T
    own = np.diag(S).copy()
    return (S > own[:, None]).sum(1), own


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n = len(omega)
    s = np.load(Z / "train.npy").astype(np.int64)
    counts, anchor, C = cooccurrence(s, n)
    col = -np.ones(n, np.int64)
    col[anchor] = np.arange(ANCHORS)
    colsum, total = C.sum(0, keepdims=True).astype(np.float64), float(C.sum())
    han = np.array([len(c) == 1 and 0x4E00 <= ord(c) <= 0x9FFF for c in omega])
    a, b = s[:-1], s[1:]
    both = han[a] & han[b]
    key, kcount = np.unique(a[both] * n + b[both], return_counts=True)
    wa, wb = key // n, key % n
    pmi = np.log2(kcount * float(len(s)) / (counts[wa].astype(np.float64) * counts[wb]))
    keep = (kcount >= MIN_PAIR) & (pmi >= MIN_PMI)
    key, kcount, wa, wb, pmi = key[keep], kcount[keep], wa[keep], wb[keep], pmi[keep]
    N = len(key)
    pos = np.flatnonzero(both)
    wid = np.searchsorted(key, a[pos] * n + b[pos])
    hit = (wid < N) & (key[np.minimum(wid, N - 1)] == a[pos] * n + b[pos])
    pos, wid = pos[hit], wid[hit]  # pos is the position of the first character
    B = around(s, pos, (-2, -1, 2, 3), col, N, wid)
    L = around(s, pos, (-2, -1, 1, 2), col, N, wid)  # what the first character sees inside the word
    R = around(s, pos, (-1, 0, 2, 3), col, N, wid)  # what the second character sees inside the word
    word = ppmi(B, colsum, total)
    first, second = ppmi(C[wa] - L, colsum, total), ppmi(C[wb] - R, colsum, total)
    assert (C[wa] - L).min() >= 0 and (C[wb] - R).min() >= 0
    comp = dict(sum=unit(first) + unit(second), first=first, second=second, product=first * second)
    perm = np.random.default_rng(SEED).permutation(N)
    comp["mismatched"] = unit(first[perm]) + unit(second[perm])
    res = dict(protocol="references/meaning_composition_protocol.md", words=int(N), min_pair_count=MIN_PAIR, min_pmi_bits=MIN_PMI, chance=1.0 / N, compositions={})
    rk = {}
    for name, v in comp.items():
        r, own = ranks(v, word)
        rk[name] = r
        res["compositions"][name] = dict(first=float((r == 0).mean()), first_ten=float((r < 10).mean()), median_rank=float(np.median(r)) + 1, mean_cosine=float(own.mean()))
    single = max(("first", "second"), key=lambda k: res["compositions"][k]["first"])
    d = (rk["sum"] == 0).astype(np.float64) - (rk[single] == 0)
    draws = np.random.default_rng(SEED + 1).integers(0, N, (BOOT, N))
    stat = d[draws].mean(1)
    res["sum_minus_better_single"] = dict(single=single, mean=float(d.mean()), lo=float(np.percentile(stat, 2.5)), hi=float(np.percentile(stat, 97.5)))
    c = res["compositions"]
    res["decision"] = dict(compose_by_addition=bool(res["sum_minus_better_single"]["lo"] > 0), more_than_twice_the_better_single=bool(c["sum"]["first"] > 2 * c[single]["first"]),
                           more_than_a_thousand_times_chance=bool(c["sum"]["first"] > 1000.0 / N), product_beats_sum=bool(c["product"]["first"] > c["sum"]["first"]))
    order = np.argsort(rk["sum"], kind="stable")
    cos = (unit(comp["sum"]) * unit(word)).sum(1)
    best = np.argsort(-cos)[:20]
    worst = np.argsort(-rk["sum"], kind="stable")[:20]
    w = lambda i: omega[wa[i]] + omega[wb[i]]
    res["composed_best"] = [dict(word=w(i), cosine=round(float(cos[i]), 3), count=int(kcount[i])) for i in best]
    res["composed_worst"] = [dict(word=w(i), rank=int(rk["sum"][i]) + 1, count=int(kcount[i])) for i in worst]
    np.savez_compressed(EVID / "words.npz", first=wa.astype(np.int32), second=wb.astype(np.int32), count=kcount.astype(np.int32), rank_sum=rk["sum"].astype(np.int32),
                        rank_first=rk["first"].astype(np.int32), rank_second=rk["second"].astype(np.int32), cosine_sum=cos.astype(np.float32))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("composed_best", "composed_worst")}, ensure_ascii=False))
    print("best:", " ".join(x["word"] for x in res["composed_best"]))
    print("worst:", " ".join(x["word"] for x in res["composed_worst"]))


if __name__ == "__main__":
    main()
