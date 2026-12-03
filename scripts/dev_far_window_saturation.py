"""Development, not a registered test: is what a network finds in the image of a far window, beyond a sum, the
saturation of counts?

E82 fitted a linear, a squares and a quadratic reading and a small network to the count image of the far window.
At 49 signs the network told 0.019 bits more than the linear reading in every block scored, and the quadratic
reading told less. Its decision says the far part is to be designed for what the network finds and the quadratic
does not. This script asks what that is, with E82's stream, kinds, blocks, steps and estimator, by fitting further
readings that are all linear in a fixed transform of the image:

    saturated   a linear reading of the counts and of log(1 + count), kind by kind
    presence    a linear reading of the counts and of whether a kind is present at all
    log only    a linear reading of log(1 + count) alone
    present only a linear reading of presence alone
    network     E82's hidden layer on the counts (repeated here; its start differs from E82's by the random draw)
    network on both   the same hidden layer given counts and log(1 + count)

If "many signs of one kind are not as many witnesses" is what the network finds, the saturated reading adds about
what the network adds and the network adds little on top of it.

The positions scored are E82's score stretch, which E82 has read: these are development numbers.

    python3 -W ignore scripts/dev_far_window_saturation.py 49      # or 16, 32
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e82_far_window_readings as e82  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/far_pair_structure"


class More(e82.Readings):
    def __init__(self, K, steps=e82.STEPS):
        super().__init__(K, True, steps, names=("linear",))
        torch = self.torch
        for name in ("saturated", "presence"):
            self.models[name] = torch.nn.Linear(2 * K, K)
        for name in ("log_only", "present_only"):
            self.models[name] = torch.nn.Linear(K, K)
        for name in ("saturated", "presence", "log_only", "present_only"):
            torch.nn.init.zeros_(self.models[name].weight)
            torch.nn.init.zeros_(self.models[name].bias)
        self.models["network_on_both"] = torch.nn.Sequential(torch.nn.Linear(2 * K, e82.HIDDEN), torch.nn.ReLU(), torch.nn.Linear(e82.HIDDEN, K))
        self.opt = {name: torch.optim.Adam(m.parameters(), lr=e82.STEP) for name, m in self.models.items()}

    def scale_from(self, n):
        super().scale_from(n)
        lg, pr = np.log1p(n), (n > 0).astype(np.float32)
        self.lmean, self.lscale = lg.mean(0), np.maximum(lg.std(0), e82.SCALE_FLOOR)
        self.pmean, self.pscale = pr.mean(0), np.maximum(pr.std(0), e82.SCALE_FLOOR)

    def inputs(self, n):
        torch = self.torch
        z = torch.from_numpy((n - self.mean) / self.scale)
        lg = torch.from_numpy((np.log1p(n) - self.lmean) / self.lscale)
        pr = torch.from_numpy(((n > 0).astype(np.float32) - self.pmean) / self.pscale)
        both = torch.cat([z, lg], 1)
        return {"linear": z, "network": z, "saturated": both, "presence": torch.cat([z, pr], 1), "log_only": lg, "present_only": pr, "network_on_both": both}


def main(name):
    window = e82.WINDOWS[name]
    t = time.time()
    stream, K = e82.kinds(e82.SCORE[1])
    print(f"{K} kinds; stream ready {time.time() - t:.0f}s", flush=True)
    R = More(K)
    blocks = e82.fit_blocks(e82.FIT_END)
    R.scale_from(np.concatenate([e82.image(stream, a, K, window)[0] for a in blocks[:4]]))
    t = time.time()
    for k, a in enumerate(blocks):
        n, y = e82.image(stream, a, K, window)
        R.learn(n, y, seed=1000 + k)
        if (k + 1) % 64 == 0:
            print(f"  block {k + 1}/{len(blocks)} step {R.step} {time.time() - t:.0f}s", flush=True)
        if R.step >= R.steps:
            break
    per = []
    for a in range(e82.SCORE[0], e82.SCORE[1], e82.BLOCK):
        n, y = e82.image(stream, a, K, window)
        per.append(R.losses(n, y))
    per = {k: np.array([p[k] for p in per]) for k in per[0]}
    tells = float((per["none"] - per["linear"]).mean())
    res = dict(note="development; E82's stream, kinds, fitting blocks, steps and estimator; scored on E82's score stretch, which E82 has read; bits a sign",
               signs=name, kinds=K, steps=R.step, linear_tells=tells, adds_to_the_linear_reading={})
    for k in per:
        if k in ("none", "linear"):
            continue
        d = per["linear"] - per[k]
        res["adds_to_the_linear_reading"][k] = dict(bits=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), share=float(d.mean() / tells), blocks_above_zero=float((d > 0).mean()))
    d = per["saturated"] - per["network_on_both"]
    res["network_adds_to_the_saturated_reading"] = dict(bits=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))))
    f = OUT / "far_window_saturation.json"
    all_ = json.loads(f.read_text()) if f.exists() else {}
    all_[name] = res
    f.write_text(json.dumps(all_, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "49")
