"""Development (not a registered test): the memories of what followed (`runs=` in ilm/mixer.py), alone, over the
whole token stream of MiniMind's text. Only these memories read the stream (a lookup and a write per order and
token: minutes, not hours); for every token of the slice each memory says which token it expects and how often it
has seen it follow. Joined with the token learner of E65 outside it,
    P(w) = share * [w is the expected token] + (1 - share) * P_below(w),
from the shortest context to the longest, the share depending on the context length and the count only (so the join
is a model); shares are fitted on one half of the slice and used on the other, both ways. This says how close the
online memories with their fixed tables come to the exact counts of scripts/dev_exact_counts_at_scale.py.
    python3 scripts/dev_facts_only.py [log2 cells per order, default 25] [orders, default 5,6,7,8,10,12,16]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "data/e65"
OUT = ROOT / "data/dev/facts"


@njit(cache=True)
def facts_pass(ids, end, a0, orders, rbits):
    R = orders.shape[0]
    tab = np.zeros((R, 1 << rbits), np.uint32)
    T = end - a0
    pred, cnt = np.full((R, T), -1, np.int32), np.zeros((R, T), np.int32)
    K1, K2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F)
    for t in range(end):
        s = ids[t]
        for r in range(R):
            k = orders[r]
            if t < k:
                continue
            h = np.uint64(0x9F1 + r) * K1
            for i in range(1, k + 1):
                h = (h ^ np.uint64(ids[t - i] + 1)) * K2
                h ^= h >> np.uint64(29)
            i = np.int64(h >> np.uint64(64 - rbits))
            ck = np.uint32((h & np.uint64(255)) | np.uint64(1))
            e = tab[r, i]
            c = np.int64(e >> np.uint32(24))
            if (e & np.uint32(255)) == ck:
                q = np.int64((e >> np.uint32(8)) & np.uint32(65535))
                if t >= a0:
                    pred[r, t - a0], cnt[r, t - a0] = q, c
                if q == s:
                    if c < 255:
                        c += 1
                elif c > 1:
                    c = c // 2
                else:
                    q, c = s, 1
                tab[r, i] = ck | (np.uint32(q) << np.uint32(8)) | (np.uint32(c) << np.uint32(24))
            elif c <= 1:
                tab[r, i] = ck | (np.uint32(s) << np.uint32(8)) | (np.uint32(1) << np.uint32(24))
            else:
                tab[r, i] = (e & np.uint32(0xFFFFFF)) | (np.uint32(c - 1) << np.uint32(24))
    used = np.zeros(R)
    for r in range(R):
        used[r] = (tab[r] != 0).mean()
    return pred, cnt, used


def join(pred, cnt, te, bm, rounds=40):
    """Bits per token of the learner with the memories laid over it, shortest context first."""
    R, T = pred.shape
    b = np.where(cnt <= 4, cnt, np.where(cnt < 8, 5, np.where(cnt < 16, 6, np.where(cnt < 32, 7, np.where(cnt < 128, 8, 9)))))
    has, hit = pred >= 0, pred == te[None, :]
    half = np.arange(T) < T // 2
    out = np.zeros(T)
    for fit, use in ((half, ~half), (~half, half)):
        lam = np.full((R, 10), 0.3)
        for it in range(rounds + 1):
            L = np.where(has, lam[np.arange(R)[:, None], b], 0.0)
            below = 2.0 ** (-bm)
            ps = np.zeros((R, T))
            for r in range(R):
                ps[r] = below
                below = L[r] * hit[r] + (1 - L[r]) * below
            if it == rounds:
                break
            reach = np.ones(T)
            num, den = np.zeros((R, 10)), np.zeros((R, 10))
            for r in range(R - 1, -1, -1):
                own = L[r] * hit[r]
                tot = own + (1 - L[r]) * ps[r]
                m = has[r] & fit
                np.add.at(num, (r, b[r][m]), (reach * own / below)[m])
                np.add.at(den, (r, b[r][m]), (reach * tot / below)[m])
                reach = reach * (1 - L[r])
            lam = np.clip((num + 0.3) / (den + 1.0), 1e-4, 1 - 1e-4)
        out[use] = below[use]
    return -np.log2(out), lam


def main():
    rbits = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    orders = np.array([int(k) for k in (sys.argv[2] if len(sys.argv) > 2 else "5,6,7,8,10,12,16").split(",")], np.int64)
    info = json.loads((E / "tokens.json").read_text())
    stream = np.memmap(E / "tokens.raw", dtype=np.int64, mode="r")
    a0, end = info["slice_start"], info["tokens"]
    t0 = time.process_time()
    pred, cnt, used = facts_pass(stream, end, a0, orders, rbits)
    cpu = time.process_time() - t0
    te = np.asarray(stream[a0:end], np.int64)
    bm = np.load(E / "token_bits.npy", mmap_mode="r")[a0:].astype(np.float64)
    bn = np.load(ROOT / "data/e64/mm_network.npz")["bits"]
    bj, lam = join(pred, cnt, te, bm)
    chars = 262145
    rec = dict(cells_log2=rbits, orders=[int(k) for k in orders], megabytes=round(len(orders) * (1 << rbits) * 4 / 1e6), cpu_seconds=round(cpu), cells_used=[round(float(u), 3) for u in used],
               expected_a_token=[round(float((pred[r] >= 0).mean()), 3) for r in range(len(orders))], right_when_expected=[round(float((pred[r] == te)[pred[r] >= 0].mean()), 3) for r in range(len(orders))],
               learner_bits_per_character=round(float(bm.sum() / chars), 4), joined_bits_per_character=round(float(bj.sum() / chars), 4), gain=round(float((bm.sum() - bj.sum()) / chars), 4),
               network_bits_per_character=round(float(bn.sum() / chars), 4))
    print(json.dumps(rec))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "facts_only.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    np.savez_compressed(OUT / f"facts_only_{rbits}_{'_'.join(str(int(k)) for k in orders)}.npz", pred=pred, cnt=cnt, joined=bj.astype(np.float32))


if __name__ == "__main__":
    main()
