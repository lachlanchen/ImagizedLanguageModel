"""Development, not a registered test: where in a passage the released network is ahead of the counting learner.

On the development stretch of MiniMind's own token stream (the 187,709 tokens before the slice) both readings exist
token by token: E74's learner, which reads each line for the first time in its one pass (data/e74/bits.npy), and the
released network (data/e65/dev_network.npz), which was trained on these very lines. The difference is set out by how
many tokens of its passage stand before the target. A passage is a line of the file.

Read with care: at the first tokens of a passage both readers know the same things, so the difference there is in
reading a short context; deeper in, the difference mixes the reading of the near context with the use of the far one.
The network has met these lines in training and the learner has not, so the table is an upper bound on what the
learner lacks; held-out lines are what E66b and E79 score.

    python3 scripts/dev_gap_by_position.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/minimind_baseline/gap_by_position_in_passage.json"
EDGES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1 << 30)


def main():
    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    d0, s0, end = info["dev_start"], info["slice_start"], info["line_end_token"]
    back = 4096
    T = np.asarray(np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[d0 - back : s0], np.int64)
    net = np.load(ROOT / "data/e65/dev_network.npz")["bits"].astype(np.float64)
    L = np.asarray(np.load(ROOT / "data/e74/bits.npy", mmap_mode="r")[d0:s0], np.float64)
    assert len(net) == len(L) == s0 - d0
    pos, c = np.zeros(len(T), np.int64), 0
    for i, t in enumerate(T):
        pos[i] = c
        c = 0 if t == end else c + 1
    pos = pos[back:]
    start = np.flatnonzero(pos == 0)
    line = np.searchsorted(start, np.arange(len(pos)), side="right")  # which passage a token belongs to
    d = L - net
    rows = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = (pos >= a) & (pos < b)
        by_line = np.bincount(line[m], weights=d[m], minlength=line.max() + 1)
        n_line = np.bincount(line[m], minlength=line.max() + 1)
        k = n_line > 0
        boot = np.random.default_rng(0).integers(0, k.sum(), (2000, k.sum()))
        means = by_line[k][boot].sum(1) / n_line[k][boot].sum(1)
        rows.append(dict(tokens_before=[int(a), int(min(b, 1 << 30) - 1) if b < (1 << 30) else None], share_of_tokens=round(float(m.mean()), 4),
                         learner=round(float(L[m].mean()), 3), network=round(float(net[m].mean()), 3), learner_minus_network=round(float(d[m].mean()), 3),
                         interval_95=[round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)],
                         bits_of_the_whole_difference=round(float((d * m).mean()), 4)))
    res = dict(what="Development: E74's learner (one pass, each line read for the first time) less the released network (trained on these lines), bits per token, by how many tokens "
                    "of the passage stand before the target; the development stretch of MiniMind's own token stream. Intervals resample passages.",
               tokens=int(len(d)), passages=int(len(start)), learner=round(float(L.mean()), 3), network=round(float(net.mean()), 3), learner_minus_network=round(float(d.mean()), 3), rows=rows)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    for r in rows:
        print(r)
    print({k: res[k] for k in ("tokens", "passages", "learner", "network", "learner_minus_network")})


if __name__ == "__main__":
    main()
