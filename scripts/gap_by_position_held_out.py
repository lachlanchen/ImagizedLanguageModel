"""Where in a passage a trained network is ahead of the counting learner, on lines neither has met.

scripts/dev_gap_by_position.py sets the released network against E74's learner by how many tokens of the passage
stand before the target, with a caveat it cannot remove: the released network was trained on those lines. E66b and
E79 read the same held-out lines (scripts/gpu/prepare_like_text.py) and keep what they said of every token:

    <E66b arm>/evals/step_<n>.npz   dev, test: the network's probability of tokens 1.. of each part (float32)
    <E79 run>/evals/at_<t>.npz      dev_frozen, test_frozen: the frozen learner's bits for every token of each part

so the same table can be had with nothing run again. A passage is a line (it ends with the line-end token). The
network reads each part in windows of --seq tokens that begin cold, so only targets whose passage began inside the
window are counted: there the network has every token of the passage before the target, as the learner has. The
table is also given by how many tokens of the window stand before the target, to show what a cold start costs.

    python3 scripts/gap_by_position_held_out.py --data runs/e66b_B/data --network runs/e66b_B/plain/evals/step_00108908.npz \
        --learner runs/e79_25/evals/at_<t>.npz --out references/evidence/gap_by_position_held_out/setting_B.json

--learner may be left out (the network's own table); --part dev|test|both (default both, reported apart).
Reads no training text and trains nothing. `--check` runs the arithmetic on a made-up stream.
"""

import argparse
import json
from pathlib import Path

import numpy as np

EDGES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1 << 30)


def places(tokens, line_end, seq):
    """For each token i >= 1 of a part: tokens of its passage before it, tokens of its window before it, whether its passage began inside the window."""
    n = len(tokens)
    start = np.zeros(n, np.int64)  # index at which the passage of token i began
    s = 0
    for i in range(n):
        start[i] = s
        if tokens[i] == line_end:
            s = i + 1
    i = np.arange(n)
    window = ((i - 1) // seq) * seq  # the network's window that predicts token i begins here (i >= 1)
    in_passage = i - start
    whole = start >= window  # the passage began inside the window: the network has all of it up to the target
    # the first passage of a part began before the part: neither reader has its beginning from this file
    whole &= start > 0
    return in_passage[1:], (i - window)[1:], whole[1:], start[1:]


def table(d, key, keep, lines, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = keep & (key >= a) & (key < b)
        if m.sum() == 0:
            continue
        row = dict(tokens_before=[int(a), None if b == EDGES[-1] else int(b - 1)], tokens=int(m.sum()), share=round(float(m.sum() / keep.sum()), 4))
        for name, v in d.items():
            row[name] = round(float(v[m].mean()), 4)
        if "learner" in d and "network" in d:
            diff = d["learner"] - d["network"]
            u, inv = np.unique(lines[m], return_inverse=True)
            tot, cnt = np.bincount(inv, weights=diff[m]), np.bincount(inv)
            pick = rng.integers(0, len(u), (2000, len(u)))
            means = tot[pick].sum(1) / cnt[pick].sum(1)
            row.update(learner_minus_network=round(float(diff[m].mean()), 4), interval_95=[round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)], passages=int(len(u)))
        rows.append(row)
    return rows


def part(tokens, line_end, seq, net_p, learner_bits):
    in_passage, in_window, whole, lines = places(tokens, line_end, seq)
    d = {}
    if net_p is not None:
        assert len(net_p) == len(tokens) - 1, (len(net_p), len(tokens))
        d["network"] = -np.log2(np.maximum(np.asarray(net_p, np.float64), 1e-12))
    if learner_bits is not None:
        assert len(learner_bits) == len(tokens), (len(learner_bits), len(tokens))
        d["learner"] = np.asarray(learner_bits, np.float64)[1:]
    everything = np.ones(len(tokens) - 1, bool)
    res = dict(tokens=int(len(tokens) - 1), passages=int((tokens == line_end).sum()), counted_by_place_in_passage=int(whole.sum()),
               all={k: round(float(v.mean()), 4) for k, v in d.items()}, where_counted={k: round(float(v[whole].mean()), 4) for k, v in d.items()},
               by_tokens_of_the_passage_before=table(d, in_passage, whole, lines),
               by_tokens_of_the_window_before=table(d, in_window, everything, lines))
    if "learner" in d and "network" in d:
        net = d["network"]
        edges = (0, 0.5, 2, 8, 1e9)
        res["by_the_network_s_loss"] = [dict(network_bits=[a, None if b > 1e8 else b], share=round(float(m.mean()), 4), learner=round(float(d["learner"][m].mean()), 4), network=round(float(net[m].mean()), 4),
                                             share_of_the_difference=round(float(((d["learner"] - net) * m).sum() / (d["learner"] - net).sum()), 4))
                                        for a, b in zip(edges[:-1], edges[1:]) for m in [(net >= a) & (net < b)] if m.any()]
    return res


def check():
    rng = np.random.default_rng(0)
    end, seq = 7, 16
    tok = rng.integers(0, 7, 400)
    tok[rng.random(400) < 0.08] = end
    in_passage, in_window, whole, lines = places(tok, end, seq)
    for i in range(1, len(tok)):  # against a plain loop
        s = i
        while s > 0 and tok[s - 1] != end:
            s -= 1
        w = ((i - 1) // seq) * seq
        assert in_passage[i - 1] == i - s and in_window[i - 1] == i - w and whole[i - 1] == (s >= w and s > 0) and lines[i - 1] == s
    assert in_window.min() == 1 and in_window.max() == seq
    p = rng.random(len(tok) - 1) * 0.9 + 0.05
    b = rng.random(len(tok)) * 8
    r = part(tok, end, seq, p, b)
    net = -np.log2(p)
    m = whole & (in_passage >= 4) & (in_passage < 8)
    row = [x for x in r["by_tokens_of_the_passage_before"] if x["tokens_before"] == [4, 7]][0]
    assert row["tokens"] == m.sum() and abs(row["learner_minus_network"] - (b[1:][m] - net[m]).mean()) < 1e-4
    assert abs(sum(x["share_of_the_difference"] for x in r["by_the_network_s_loss"]) - 1) < 1e-3
    assert sum(x["tokens"] for x in r["by_tokens_of_the_window_before"]) == len(tok) - 1
    print("check passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--network")
    ap.add_argument("--learner")
    ap.add_argument("--out")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--line-end", type=int, default=201)
    ap.add_argument("--part", default="both", choices=("dev", "test", "both"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    data = Path(a.data)
    net = np.load(a.network) if a.network else None
    lea = np.load(a.learner) if a.learner else None
    res = dict(what="Bits per token on held-out lines by place in the passage: a network of E66b and the frozen learner of E79 on the same tokens. A passage is a line. By place in the passage only targets "
                    "whose passage began inside the network's window are counted (and not the first passage of a part). Intervals resample passages. Nothing is run again: both readings were kept by their runs.",
               data=str(data), network=a.network, learner=a.learner, seq=a.seq, line_end=a.line_end, parts={})
    for k in (("dev", "test") if a.part == "both" else (a.part,)):
        tok = np.load(data / f"{k}_tokens.npy").astype(np.int64)
        res["parts"][k] = part(tok, a.line_end, a.seq, None if net is None else net[k], None if lea is None else lea[f"{k}_frozen"])
        print(k, json.dumps({x: res["parts"][k][x] for x in ("tokens", "passages", "counted_by_place_in_passage", "all", "where_counted")}))
        for row in res["parts"][k]["by_tokens_of_the_passage_before"]:
            print("  ", json.dumps(row))
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
