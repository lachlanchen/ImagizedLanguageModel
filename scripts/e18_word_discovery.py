"""E18 (references/word_discovery_protocol.md): word boundaries in an unspaced
letter stream from branching entropy, with counts only.

Writes references/evidence/e18_word_discovery/result.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_ptlm_efficiency import boot_mean  # noqa: E402

EVID = ROOT / "references/evidence/e18_word_discovery"
SHARD = ROOT / "data/raw/passage-pointer/lambada-train.parquet"
N_COUNT, N_EVAL, KMAX, MIN_COUNT, A = 2 ** 23, 2 ** 18, 6, 5, 26


def letters(text):
    """Lower-case letter codes 0..25 and, for every letter but the first, whether a non-letter preceded it."""
    b = np.frombuffer(text.lower().encode("ascii", "ignore"), np.uint8)
    is_l = (b >= 97) & (b <= 122)
    idx = np.flatnonzero(is_l)
    codes = (b[idx] - 97).astype(np.int8)
    gap = np.diff(idx) > 1  # gold boundary before letter i + 1
    return codes, gap


def stream(indices, texts, n):
    codes, gaps, book = [], [], []
    total = 0
    for k, i in enumerate(indices):
        c, g = letters(texts[i])
        if len(c) < 2:
            continue
        codes.append(c)
        gaps.append(np.r_[True, g])  # a boundary at the start of every book
        book.append(np.full(len(c), k, np.int32))
        total += len(c)
        if total >= n:
            break
    return np.concatenate(codes)[:n], np.concatenate(gaps)[:n], np.concatenate(book)[:n]


def entropy_tables(s):
    """For k = 1..KMAX: next-letter count matrices for every k-letter context, as
    (sorted context keys, 26-column counts)."""
    out = {}
    s64 = s.astype(np.int64)
    for k in range(1, KMAX + 1):
        ctx = np.zeros(len(s) - k, np.int64)
        for j in range(k):
            ctx = ctx * A + s64[j : len(s) - k + j]
        nxt = s64[k:]
        key = ctx * A + nxt
        uk, cnt = np.unique(key, return_counts=True)
        uc, inv = np.unique(uk // A, return_inverse=True)
        M = np.zeros((len(uc), A), np.int64)
        M[inv, uk % A] = cnt
        tot = M.sum(1)
        P = M / tot[:, None]
        H = -(np.where(P > 0, P * np.log2(np.maximum(P, 1e-300)), 0)).sum(1)
        out[k] = (uc, tot, H)
    return out


def branching(s, tables, k_max):
    """Entropy of the next letter after each position's preceding context, using the
    longest context of at most k_max letters seen at least MIN_COUNT times.
    Returns H[i] = entropy of the letter following position i (context ends at i)."""
    n = len(s)
    s64 = s.astype(np.int64)
    H = np.full(n, np.log2(A))
    done = np.zeros(n, bool)
    for k in range(k_max, 0, -1):
        uc, tot, Hk = tables[k]
        ctx = np.zeros(n, np.int64)
        valid = np.arange(n) >= k - 1
        for j in range(k):
            ctx = ctx * A + np.where(valid, s64[np.maximum(np.arange(n) - (k - 1) + j, 0)], 0)
        r = np.minimum(np.searchsorted(uc, ctx), len(uc) - 1)
        ok = valid & (uc[r] == ctx) & (tot[r] >= MIN_COUNT) & ~done
        H[ok] = Hk[r[ok]]
        done |= ok
    return H


def scores(s, fwd, bwd, k):
    """Score of the gap before letter i (i = 1..n-1): forward entropy after s[..i-1] plus
    backward entropy before s[i..]."""
    Hf = branching(s, fwd, k)  # Hf[i-1]: next-letter entropy after the context ending at i-1
    Hb = branching(s[::-1], bwd, k)[::-1]  # Hb[i]: previous-letter entropy before the context starting at i
    return Hf[:-1] + Hb[1:]


def prf(pred, gold):
    tp = float((pred & gold).sum())
    p = tp / max(pred.sum(), 1)
    r = tp / max(gold.sum(), 1)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def word_f1(pred, gold):
    """Words are maximal spans between boundaries; a predicted word is right when it is a gold word."""
    def spans(b):
        cut = np.flatnonzero(np.r_[True, b, True])
        return set(zip(cut[:-1].tolist(), cut[1:].tolist()))
    sp, sg = spans(pred), spans(gold)
    tp = len(sp & sg)
    p, r = tp / max(len(sp), 1), tp / max(len(sg), 1)
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((ROOT / "references/evidence/ptlm_v1/data.json").read_text())
    texts = [v["text"] for batch in pq.ParquetFile(SHARD).iter_batches(batch_size=64, columns=["text"]) for v in batch.to_pylist()]
    split = {k: [b["index"] for b in receipt["books"][k]] for k in ("memory", "tilt", "held")}
    tr, _, _ = stream(split["memory"], texts, N_COUNT)
    dev, dev_gold, _ = stream(split["tilt"], texts, N_EVAL)
    test, test_gold, test_book = stream(split["held"], texts, N_EVAL)
    fwd, bwd = entropy_tables(tr), entropy_tables(tr[::-1].copy())
    dg, tg = dev_gold[1:], test_gold[1:]
    # threshold rule: k and the threshold chosen on dev
    best = None
    for k in range(2, KMAX + 1):
        sc = scores(dev, fwd, bwd, k)
        for th in np.quantile(sc, np.linspace(0.5, 0.95, 46)):
            f = prf(sc > th, dg)[2]
            if best is None or f > best[0]:
                best = (f, k, float(th))
    _, k_star, th_star = best
    sc = scores(test, fwd, bwd, k_star)
    pred_th = sc > th_star
    s4 = scores(test, fwd, bwd, 4)
    pred_peak = np.r_[False, (s4[1:-1] > s4[:-2]) & (s4[1:-1] > s4[2:]), False]
    rng = np.random.default_rng(20261130)
    rate = float(tg.mean())
    pred_rand = rng.random(len(tg)) < rate
    pred_all = np.ones(len(tg), bool)
    gb = test_book[1:]

    def f1_boot(pred):
        """Book-bootstrap interval of boundary F1."""
        books = np.unique(gb)
        stats = []
        r2 = np.random.default_rng(7)
        per = [(float((pred & tg)[gb == b].sum()), float(pred[gb == b].sum()), float(tg[gb == b].sum())) for b in books]
        per = np.array(per)
        for _ in range(2000):
            d = per[r2.integers(0, len(books), len(books))].sum(0)
            p, r = d[0] / max(d[1], 1), d[0] / max(d[2], 1)
            stats.append(2 * p * r / (p + r) if p + r else 0.0)
        return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]

    res = dict(protocol="references/word_discovery_protocol.md", count_letters=int(len(tr)), test_letters=int(len(test)),
               test_books=int(len(np.unique(test_book))), gold_boundary_rate=rate, mean_word_length=1 / rate,
               chosen=dict(k=k_star, threshold=th_star, dev_f1=best[0]), rules={})
    for name, pred in (("threshold", pred_th), ("peak_k4", pred_peak), ("every_gap", pred_all), ("random_at_gold_rate", pred_rand)):
        p, r, f = prf(pred, tg)
        res["rules"][name] = dict(precision=p, recall=r, f1=f, f1_interval=f1_boot(pred), word_f1=word_f1(pred, tg),
                                  predicted_rate=float(pred.mean()))
    base = max(res["rules"]["every_gap"]["f1"], res["rules"]["random_at_gold_rate"]["f1"])
    res["decision_words_discoverable"] = bool(res["rules"]["threshold"]["f1_interval"][0] > base and res["rules"]["peak_k4"]["f1_interval"][0] > base)
    # an example: the first 120 test letters with the discovered boundaries
    seg = "".join(chr(97 + c) + (" " if i < len(pred_th) and pred_th[i] else "") for i, c in enumerate(test[:120]))
    gold = "".join(chr(97 + c) + (" " if i < len(tg) and tg[i] else "") for i, c in enumerate(test[:120]))
    res["example"] = dict(discovered=seg, gold=gold)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
