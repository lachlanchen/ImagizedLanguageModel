#!/usr/bin/env python3
"""Development: would a pointer over the passage's own signs add to the learner of E74?

`scripts/e74_gap_by_repetition.py` finds two fifths of the network's lead on tokens that
the passage has shown and that return after a neighbour they have not followed. A
pointer puts probability on the passage's signs directly: the weight of a candidate is
how recently and how often the passage has shown it, times how well it fits after the
last sign (the count of the pair in earlier text). This script measures, away from
the slice, what such a pointer adds to E74's learner when the two are joined as a
mixture whose share depends only on what has been read (so the join is a model):

    p = (1 - share) * p_learner + share * p_pointer.

The learner's probabilities are its frozen per-token losses over the stream
(`data/e74/bits.npy`, every token predicted before it was learned from). Pair counts
come from the first 2^27 tokens. The share and the two exponents are fitted on one
stretch and the gain is read on another. Development only: nothing here is a
registered test, and the slice is not read.

    python3 scripts/dev_pointer_over_passage.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOKENS = ROOT / "data/e65/tokens.raw"
BITS = ROOT / "data/e74/bits.npy"
STREAM = ROOT / "data/e65/tokens.json"
OUT = ROOT / "data/dev/pointer/result.json"
COUNTED = 1 << 27
FIT = (1 << 28, (1 << 28) + (1 << 19))
READ = ((1 << 28) + (1 << 21), (1 << 28) + (1 << 21) + (1 << 19))
DECAYS = (1.0, 0.98)
FITS = (0.0, 0.5, 1.0)
KAPPA = 4.0


def pair_counts(tokens, signs):
    big = np.zeros((signs, signs), np.float32)
    step = 1 << 24
    for a in range(0, COUNTED, step):
        x = np.asarray(tokens[a:min(a + step, COUNTED) + 1])
        np.add.at(big, (x[:-1], x[1:]), 1.0)
    return big


def pointer(tokens, lo, hi, big, uni, end):
    """For every token of the stretch: the pointer's probability of it under each
    setting, and what was known before it (place in passage, distinct signs so far)."""
    n = hi - lo
    s = np.asarray(tokens[lo:hi])
    out = np.zeros((len(DECAYS), len(FITS), n))
    place = np.zeros(n, np.int64)
    distinct = np.zeros(n, np.int64)
    prev_met = np.zeros(n, bool)
    row_total = big.sum(axis=1)
    ids, where, weights, p = [], {}, [np.zeros(0) for _ in DECAYS], 0
    met_twice = set()
    for i in range(n):
        t = int(s[i])
        place[i], distinct[i] = p, len(ids)
        if p >= 1 and ids:
            a = int(s[i - 1])
            prev_met[i] = a in met_twice
            cand = np.fromiter(ids, np.int64, len(ids))
            fit = (big[a, cand] + KAPPA * uni[cand]) / (row_total[a] + KAPPA)
            k = where.get(t)
            if k is not None:
                for d in range(len(DECAYS)):
                    for f, g in enumerate(FITS):
                        w = weights[d] * fit ** g
                        out[d, f, i] = w[k] / w.sum()
        k = where.get(t)
        if k is None:
            where[t] = len(ids)
            ids.append(t)
            weights = [np.append(w * dec, 1.0) for w, dec in zip(weights, DECAYS)]
        else:
            met_twice.add(t)
            weights = [w * dec for w, dec in zip(weights, DECAYS)]
            for w in weights:
                w[k] += 1.0
        p += 1
        if t == end:
            ids, where, weights, p = [], {}, [np.zeros(0) for _ in DECAYS], 0
            met_twice = set()
    return out, place, distinct, prev_met


def context(place, distinct, prev_met):
    """What the share may depend on: how much of the passage has been read, and whether
    the last sign had been met in it before."""
    b = np.digitize(distinct, (1, 4, 8, 16, 32, 64, 128))
    return b * 2 + prev_met


def fit_share(pl, pp, ctx, rounds=60):
    share = np.full(ctx.max() + 1, 0.2)
    for _ in range(rounds):
        lam = share[ctx]
        r = lam * pp / ((1 - lam) * pl + lam * pp + 1e-300)
        num = np.bincount(ctx, r, len(share))
        den = np.bincount(ctx, minlength=len(share))
        share = np.where(den > 0, num / np.maximum(den, 1), share).clip(1e-4, 0.95)
    return share


def bits(pl, pp, share, ctx):
    lam = share[ctx]
    return -np.log2((1 - lam) * pl + lam * pp)


def main():
    stream = json.loads(STREAM.read_text())
    tokens = np.memmap(TOKENS, dtype=np.int64, mode="r")
    learner = np.load(BITS, mmap_mode="r")
    signs, end = stream["signs"], stream["line_end_token"]
    big = pair_counts(tokens, signs)
    uni = big.sum(axis=0) / big.sum()
    res = dict(counted_tokens=COUNTED, fit=FIT, read=READ, decays=DECAYS, fits=FITS, settings=[])
    data = {}
    for name, (lo, hi) in (("fit", FIT), ("read", READ)):
        pp, place, distinct, prev_met = pointer(tokens, lo, hi, big, uni, end)
        data[name] = dict(pp=pp, ctx=context(place, distinct, prev_met),
                          pl=np.exp2(-np.asarray(learner[lo:hi], np.float64)),
                          s=np.asarray(tokens[lo:hi]))
    base = float(-np.log2(data["read"]["pl"]).mean())
    res["learner_bits_per_token_on_read"] = base
    best = None
    for d in range(len(DECAYS)):
        for f in range(len(FITS)):
            share = fit_share(data["fit"]["pl"], data["fit"]["pp"][d, f], data["fit"]["ctx"])
            b = bits(data["read"]["pl"], data["read"]["pp"][d, f], share, data["read"]["ctx"])
            gain = float(b.mean() - base)
            row = dict(decay=DECAYS[d], fit=FITS[f], gain_bits_per_token=gain,
                       pointer_right_share=float((data["read"]["pp"][d, f] > 0).mean()),
                       mean_pointer_probability_when_in_passage=float(
                           data["read"]["pp"][d, f][data["read"]["pp"][d, f] > 0].mean()))
            res["settings"].append(row)
            print(row, flush=True)
            if best is None or gain < best[0]:
                best = (gain, d, f, share, b)
    gain, d, f, share, b = best
    res["best"] = dict(decay=DECAYS[d], fit=FITS[f], gain_bits_per_token=gain, share_by_context=share.tolist())
    # where the gain falls, by the classes of e74_gap_by_repetition
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from e74_gap_by_repetition import classes, NAMES
    kind, _ = classes(data["read"]["s"], end)
    base_bits = -np.log2(data["read"]["pl"])
    res["best"]["by_class"] = {NAMES[k]: dict(share_of_tokens=float((kind == k).mean()),
                                              learner=float(base_bits[kind == k].mean()),
                                              joined=float(b[kind == k].mean()),
                                              part_of_gain=float((b - base_bits)[kind == k].sum() / len(b)))
                               for k in range(5)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["best"], indent=1))


if __name__ == "__main__":
    main()
