"""Development (not a registered test): what an exact memory of the whole text would know. For every token of the
slice of MiniMind's text, the exact counts, over all 298.7 million tokens before the slice, of the runs of 1 to 8
tokens that end with it and of their contexts (how often each was met, how many different tokens followed), found by
reading the stream once per order (runs of up to 13 tokens). Joined from short to long by Witten and Bell's rule
    P_k(w) = (c_k(w) + d_k P_{k-1}(w)) / (n_k + d_k),   P_0 uniform over the 6,400 tokens,
this is a memory with no limit on its tables and with nothing else (no passage, no mixing). Against it: the token
learner of E65, whose tables are fixed at 5 GB, and MiniMind.
    python3 scripts/dev_exact_counts_at_scale.py
"""

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M, E = ROOT / "data/minimind", ROOT / "data/e65"
OUT = ROOT / "references/evidence/minimind_baseline/exact_counts_at_scale.json"
WORK = ROOT / "data/dev/exact_counts"
KMAX, V, STEP = 12, 6400, 1 << 22
P = np.uint64(0x9E3779B97F4A7C15)


def run_keys(ids, k):
    """Key of the k tokens ending at each position, oldest first, as a wrapping product; valid from position k-1."""
    x = ids.astype(np.uint64) + np.uint64(1)
    h = np.zeros(len(ids), np.uint64)
    for d in range(k - 1, -1, -1):  # token d places back
        part = np.zeros(len(ids), np.uint64)
        part[d:] = x[: len(ids) - d]
        h = h * P + part
    return h


def bucket(x):
    """0 for 0, then one bucket to each doubling: 1, 2-3, 4-7, ..."""
    return np.where(x > 0, np.floor(np.log2(np.maximum(x, 1))).astype(np.int64) + 1, 0)


def fitted(c, n, d, bm, bn, chars, rounds=30):
    """The same memory with its shares learned: at every order the share given to the exact counts depends on the order,
    on how often the context was met and on how many different tokens followed it (never on the token itself, so every
    estimate is a model). Shares are fitted on one half of the slice and used on the other, both ways. Then the
    memory is mixed with the learner token by token, the memory's share depending on the longest context met and
    how often, fitted the same way."""
    K, T = c.shape
    NB = 30
    bn_ = np.minimum(bucket(n), NB - 1)  # how often the context was met
    bd_ = np.minimum(bucket(d), 7)  # how many different tokens followed
    has = n > 0
    ml = np.where(has, c / np.maximum(n, 1), 0.0)
    half = np.arange(T) < T // 2
    p_all = np.zeros(T)
    for fit, use in ((half, ~half), (~half, half)):
        lam = np.full((K, NB, 8), 0.5)
        for it in range(rounds + 1):
            L = np.where(has, lam[np.arange(K)[:, None], bn_, bd_], 0.0)  # share of the exact counts at each order
            below = np.full(T, 1.0 / V)
            ps = np.zeros((K, T))  # P_{k-1} at each order
            for k in range(K):
                ps[k] = below
                below = L[k] * ml[k] + (1 - L[k]) * below
            if it == rounds:
                break
            # how much of each token's probability came from the exact counts of order k, given that order k was reached
            reach = np.ones(T)  # weight with which the estimate of order k enters the final one
            num, den = np.zeros((K, NB, 8)), np.zeros((K, NB, 8))
            for k in range(K - 1, -1, -1):
                own = L[k] * ml[k]
                tot = own + (1 - L[k]) * ps[k]
                r_own = reach * own / np.maximum(below, 1e-300)
                r_all = reach * tot / np.maximum(below, 1e-300)
                m = has[k] & fit
                np.add.at(num, (k, bn_[k][m], bd_[k][m]), r_own[m])
                np.add.at(den, (k, bn_[k][m], bd_[k][m]), r_all[m])
                reach = reach * (1 - L[k])
            lam = np.clip((num + 0.5) / (den + 1.0), 1e-4, 1 - 1e-4)
        p_all[use] = below[use]
    bw = -np.log2(p_all)
    # mixed with the learner: the memory's share by the longest context met with any follower, and how often
    longest = np.zeros(T, np.int64)
    for k in range(K):
        longest[has[k]] = k
    often = np.minimum(bucket(n[longest, np.arange(T)]), 12)
    pm = 2.0 ** (-bm)
    joined = np.zeros(T)
    for fit, use in ((half, ~half), (~half, half)):
        share = np.full((K, 13), 0.3)
        for it in range(40):
            w = share[longest, often]
            r = w * p_all / (w * p_all + (1 - w) * pm)
            num, den = np.zeros((K, 13)), np.zeros((K, 13))
            np.add.at(num, (longest[fit], often[fit]), r[fit])
            np.add.at(den, (longest[fit], often[fit]), 1.0)
            share = np.clip((num + 0.3) / (den + 1.0), 1e-3, 1 - 1e-3)
        w = share[longest, often]
        joined[use] = (w * p_all + (1 - w) * pm)[use]
    bj = -np.log2(joined)
    # and the pair mixed with MiniMind (all three give every next token a probability, so the mixture is a model)
    pn = 2.0 ** (-bn)
    three = np.zeros(T)
    for fit, use in ((half, ~half), (~half, half)):
        share = np.full((K, 13), 0.3)
        for it in range(40):
            w = share[longest, often]
            r = w * joined / (w * joined + (1 - w) * pn)
            num, den = np.zeros((K, 13)), np.zeros((K, 13))
            np.add.at(num, (longest[fit], often[fit]), r[fit])
            np.add.at(den, (longest[fit], often[fit]), 1.0)
            share = np.clip((num + 0.3) / (den + 1.0), 1e-3, 1 - 1e-3)
        w = share[longest, often]
        three[use] = (w * joined + (1 - w) * pn)[use]
    b3 = -np.log2(three)
    two = np.zeros(T)  # the learner alone with MiniMind, shares fitted the same way, for comparison
    for fit, use in ((half, ~half), (~half, half)):
        share = np.full((K, 13), 0.3)
        for it in range(40):
            w = share[longest, often]
            r = w * pm / (w * pm + (1 - w) * pn)
            num, den = np.zeros((K, 13)), np.zeros((K, 13))
            np.add.at(num, (longest[fit], often[fit]), r[fit])
            np.add.at(den, (longest[fit], often[fit]), 1.0)
            share = np.clip((num + 0.3) / (den + 1.0), 1e-3, 1 - 1e-3)
        w = share[longest, often]
        two[use] = (w * pm + (1 - w) * pn)[use]
    b2 = -np.log2(two)
    with_network = dict(network_with_the_learner_bits_per_character=float(b2.sum() / chars), network_with_the_learner_and_the_exact_memory_bits_per_character=float(b3.sum() / chars),
                        gain_over_the_network_alone=dict(with_the_learner=float((bn.sum() - b2.sum()) / chars), with_the_learner_and_the_exact_memory=float((bn.sum() - b3.sum()) / chars)))
    return dict(with_minimind=with_network, note="shares fitted on one half of the slice and used on the other, both ways", exact_counts_bits_per_token=float(bw.mean()), exact_counts_bits_per_character=float(bw.sum() / chars),
                joined_with_the_learner_bits_per_token=float(bj.mean()), joined_with_the_learner_bits_per_character=float(bj.sum() / chars),
                learner_bits_per_character=float(bm.sum() / chars), network_bits_per_character=float(bn.sum() / chars),
                gain_over_the_learner_bits_per_character=float((bm.sum() - bj.sum()) / chars), share_of_the_gap_to_the_network_closed=float((bm.sum() - bj.sum()) / (bm.sum() - bn.sum())))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    info = json.loads((E / "tokens.json").read_text())
    stream = np.memmap(E / "tokens.raw", dtype=np.int64, mode="r")
    a0 = info["slice_start"]
    te = np.asarray(stream[a0:], np.int64)
    T = len(te)
    bm = np.load(E / "token_bits.npy", mmap_mode="r")[a0:].astype(np.float64)
    bn = np.load(ROOT / "data/e64/mm_network.npz")["bits"]
    lead = np.asarray(stream[a0 - KMAX : a0], np.int64)  # the tokens just before the slice, so that its first contexts are whole
    full = np.concatenate([lead, te])
    c = np.zeros((KMAX + 1, T))  # c[k]: how often the token followed its k-token context
    n = np.zeros((KMAX + 1, T))  # n[k]: how often that context was met (followed by anything)
    d = np.zeros((KMAX + 1, T))  # d[k]: how many different tokens followed it
    t0 = time.process_time()
    for k in range(0, KMAX + 1):
        keep = WORK / f"order_{k}.npz"
        if keep.exists():
            z = np.load(keep)
            c[k], n[k], d[k] = z["c"], z["n"], z["d"]
            continue
        if k == 0:
            cnt = np.zeros(V)
            for a in range(0, a0, STEP):
                cnt += np.bincount(np.asarray(stream[a : min(a + STEP, a0)]), minlength=V)
            c[0], n[0], d[0] = cnt[te], a0, float((cnt > 0).sum())
        else:
            ctx = run_keys(full, k)[KMAX - 1 : KMAX - 1 + T]  # the k tokens before each slice position
            uniq, inv = np.unique(ctx, return_inverse=True)
            U = len(uniq)
            met = np.zeros(U)
            followed = np.zeros(U * V, np.uint8) if k <= 7 else None  # for long contexts the pairs met are few: they are listed instead
            listed = []
            with_token = np.zeros(T)
            pair = inv.astype(np.int64) * V + te
            order = np.argsort(pair, kind="stable")
            pu, pstart = np.unique(pair[order], return_index=True)
            pc = np.zeros(len(pu))
            for a in range(0, a0, STEP):
                lo = max(0, a - k)
                seg = np.asarray(stream[lo : min(a + STEP, a0)], np.int64)
                keys = run_keys(seg[:-1], k)[k - 1 :]  # contexts ending at seg positions k-1 .. len-2
                nxt = seg[k:]
                first = a - lo  # skip pairs whose successor lies before a (counted by the previous piece)
                sel = np.arange(len(nxt)) + k >= first
                keys, nxt = keys[sel], nxt[sel]
                i = np.minimum(np.searchsorted(uniq, keys), U - 1)
                ok = uniq[i] == keys
                i, nxt = i[ok], nxt[ok]
                met += np.bincount(i, minlength=U)
                flat = i * V + nxt
                if followed is not None:
                    followed[flat] = 1
                else:
                    listed.append(np.unique(flat))
                j = np.minimum(np.searchsorted(pu, flat), len(pu) - 1)
                okp = pu[j] == flat
                pc += np.bincount(j[okp], minlength=len(pu))
            if followed is not None:
                distinct = followed.reshape(U, V).sum(1).astype(np.float64)
                del followed
            else:
                distinct = np.bincount(np.unique(np.concatenate(listed)) // V, minlength=U).astype(np.float64)
            with_token[order] = np.repeat(pc, np.diff(np.append(pstart, T)))
            c[k], n[k], d[k] = with_token, met[inv], distinct[inv]
        np.savez(keep, c=c[k], n=n[k], d=d[k])
        print(json.dumps(dict(order=k, contexts_met=float((n[k] > 0).mean()), runs_met=float((c[k] > 0).mean()), cpu_seconds=round(time.process_time() - t0))), flush=True)
    # Witten-Bell, from short to long, for every greatest order
    p = np.full(T, 1.0 / V)
    by_order = {}
    for k in range(0, KMAX + 1):
        has = n[k] > 0
        p = np.where(has, (c[k] + d[k] * p) / np.maximum(n[k] + d[k], 1e-300), p)
        by_order[k] = float(-np.log2(p).mean())
    bw = -np.log2(p)
    chars = 262145
    longest = np.zeros(T, np.int64) - 1
    for k in range(0, KMAX + 1):
        longest[c[k] > 0] = k
    rows = [dict(kind=f"longest run met with the token: {k} before it" if k >= 0 else "token never met", share_of_tokens=float((longest == k).mean()), exact_counts=float(bw[longest == k].mean()) if (longest == k).any() else 0.0,
                 learner=float(bm[longest == k].mean()) if (longest == k).any() else 0.0, network=float(bn[longest == k].mean()) if (longest == k).any() else 0.0) for k in range(-1, KMAX + 1)]
    best = np.minimum(bw, bm)
    res = dict(tokens=T, tokens_before=int(a0), greatest_order=KMAX, bits_per_token=dict(exact_counts=float(bw.mean()), learner=float(bm.mean()), network=float(bn.mean()), exact_counts_by_greatest_order=by_order,
                                                                                  better_of_exact_and_learner_at_each_token=float(best.mean())),
               bits_per_character=dict(exact_counts=float(bw.sum() / chars), learner=float(bm.sum() / chars), network=float(bn.sum() / chars)),
               share_of_tokens_where_exact_counts_beat_the_learner=float((bw < bm).mean()), rows=rows)
    for share in (0.2, 0.3, 0.5):  # a plain mixture of the two, token by token: a lower bound on what the learner would gain from such a memory
        res[f"mixture_share_{share}"] = float((-np.log2(share * 2.0 ** (-bw) + (1 - share) * 2.0 ** (-bm))).mean())
    res["fitted"] = fitted(c, n, d, bm, bn, chars)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    for r in rows:
        print(f"  {r['kind']:48s} {100 * r['share_of_tokens']:5.1f}%  exact {r['exact_counts']:6.2f}  learner {r['learner']:6.2f}  network {r['network']:6.2f}")


if __name__ == "__main__":
    main()
