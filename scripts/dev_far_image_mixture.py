#!/usr/bin/env python3
"""Development, not a registered test: is a mixture of topics a better reading of the far image than a linear,
a quadratic or a small network reading?

`IlmTheory.Bag.mixture_predictive_softmax`: for a source whose far signs are exchangeable, the prediction is a
softmax over topics of linear readings of the superposed image, followed by a mixture of the topics' own
predictions. This fits that form (K topics) beside the readings of E82 on the far window of 49 signs, at 64
kinds by topic, with a quarter of E82's fitting positions, and scores on the 2^22 tokens the first development
look used (276,824,064 to 281,018,368). E82's and E83's score stretches are not opened.

    nice -n 19 python3 -W ignore scripts/dev_far_image_mixture.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e82_far_window_readings as e82  # noqa: E402

SCORE = (276824064, 281018368)
STEPS, BLOCKS = 1024, 64
TOPICS = (8, 32, 128)


class Mixture(torch.nn.Module):
    """P(y | n) = sum_T softmax_T(G z + g) q_T(y), q_T = softmax of a row for each topic."""

    def __init__(self, K, topics):
        super().__init__()
        self.gate = torch.nn.Linear(K, topics)
        self.rows = torch.nn.Parameter(torch.randn(topics, K) * 0.1)

    def forward(self, z):  # returns log-probabilities
        return torch.logsumexp(torch.log_softmax(self.gate(z), 1)[:, :, None] + torch.log_softmax(self.rows, 1)[None], 1)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    t = time.time()
    stream, K = e82.kinds(SCORE[1])
    print(f"{K} kinds, stream ready {time.time() - t:.0f}s", flush=True)
    window = e82.WINDOWS["49"]
    R = e82.Readings(K, True, STEPS)
    mix = {f"mixture{k}": Mixture(K, k) for k in TOPICS}
    opt = {name: torch.optim.Adam(m.parameters(), lr=e82.STEP) for name, m in mix.items()}
    blocks = e82.fit_blocks(e82.FIT_END, BLOCKS, seed=3)
    R.scale_from(np.concatenate([e82.image(stream, a, K, window)[0] for a in blocks[:4]]))
    step = 0
    for k, a in enumerate(blocks):
        n, y = e82.image(stream, a, K, window)
        order = np.random.default_rng(2000 + k).permutation(len(y))
        R.learn(n, y, seed=2000 + k)  # the same order of positions
        for b in range(0, len(y), e82.BATCH):
            sel = order[b : b + e82.BATCH]
            z = torch.from_numpy((n[sel] - R.mean) / R.scale)
            tgt = torch.from_numpy(y[sel])
            for name, m in mix.items():
                for g in opt[name].param_groups:
                    g["lr"] = e82.STEP * (1 - step / STEPS)
                opt[name].zero_grad()
                torch.nn.functional.nll_loss(m(z), tgt).backward()
                opt[name].step()
            step += 1
        if (k + 1) % 16 == 0:
            print(f"  block {k + 1}/{BLOCKS} {time.time() - t:.0f}s", flush=True)
    per = []
    for a in range(SCORE[0], SCORE[1], e82.BLOCK * 4):  # every fourth block of the stretch
        n, y = e82.image(stream, a, K, window)
        row = R.losses(n, y)
        with torch.no_grad():
            z = torch.from_numpy((n - R.mean) / R.scale)
            for name, m in mix.items():
                row[name] = float(torch.nn.functional.nll_loss(m(z), torch.from_numpy(y))) / np.log(2)
        per.append(row)
    mean = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    out = dict(note="development, not registered", kinds=K, steps=STEPS, loss=mean, linear_tells=mean["none"] - mean["linear"],
               adds_to_linear={k: mean["linear"] - v for k, v in mean.items() if k not in ("none", "linear")})
    print(json.dumps(out, indent=1))
    (ROOT / "references/evidence/far_pair_structure/mixture_reading_development.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
