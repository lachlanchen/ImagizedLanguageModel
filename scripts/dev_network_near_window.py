"""Development, not a registered test: how many tokens of near context the released network needs to pass the
counting learner, by what the passage holds of each target.

`scripts/dev_learner_on_e85_targets.py` found that five sixths of the learner's gap to the network is at targets that
no earlier pair of the passage gives away, and that there the learner is behind the network given sixteen tokens.
This script asks where in those sixteen tokens the network's lead is made. Every one of E85's 6,400 own-text targets
is scored by MiniMind as released, forward only, with exactly the k tokens before it and nothing else (k = 1 to 64),
and set beside E74's learner on the same target, in the four classes of the earlier script.

A context of k tokens begins in the middle of a line, which the network never met in training; E85's control showed
that this costs it. So the network's numbers here are upper bounds on what k tokens allow, and a k at which it is
already level with the learner is an upper bound on the k it needs.

    python3 -W ignore scripts/dev_network_near_window.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e85_shuffled_far_context as e85  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/learner_against_network_by_target"
D = ROOT / "data/dev/near_window"
KS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64)
NAMES = ("new in the passage", "seen, not after this token", "seen after this token", "seen after these two tokens")


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    D.mkdir(parents=True, exist_ok=True)
    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    s0 = info["slice_start"]
    t, cases, _ = e85.cases_of("own", 800)
    Z = np.load(e85.EVID / "own_bits.npz")
    assert np.array_equal(cases, Z["cases"])
    learner = np.load(ROOT / "data/e74/bits.npy", mmap_mode="r")
    n, J = len(cases), e85.J
    place = np.array([[int(s) + int(t0) + j for j in range(J)] for s, t0 in cases])  # in the slice
    L = np.array([[float(learner[s0 + p]) for p in row] for row in place])
    cls = np.zeros((n, J), int)
    for i, (s, t0) in enumerate(cases):
        for j in range(J):
            p = place[i, j]
            past, tgt = t[s:p], t[p]
            occ = np.flatnonzero(past == tgt)
            if len(occ):
                o1, o2 = occ[occ > 0], occ[occ > 1]
                pair = bool(np.any(past[o1 - 1] == t[p - 1]))
                triple = bool(np.any((past[o2 - 1] == t[p - 1]) & (past[o2 - 2] == t[p - 2])))
                cls[i, j] = 3 if triple else 2 if pair else 1
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(e85.M / "MiniMind2-Small")
    model = AutoModelForCausalLM.from_pretrained(e85.M / "MiniMind2-Small", torch_dtype=torch.float32).eval()
    net = {}
    for k in KS:
        f = D / f"own_k{k}.npy"
        if not f.exists():
            inputs = [t[p - k : p] for p in place.reshape(-1)]  # every case has at least 80 tokens of its passage before it
            bits = e85.score(model, tok.bos_token_id, inputs, [t[p : p + 1] for p in place.reshape(-1)])
            np.save(f, bits.reshape(n, J))
            print(k, round(float(bits.mean()), 4), flush=True)
        net[k] = np.load(f)
    full = Z["A_0"].astype(np.float64)
    res = dict(note="development; MiniMind as released given exactly the k tokens before each of E85's own-text targets, and E74's learner on the same targets; bits per token",
               targets=int(n * J), tokens_given=list(KS), all=dict(learner=float(L.mean()), network_with_the_passage=float(full.mean()), network={str(k): float(net[k].mean()) for k in KS}), classes=[])
    for c, name in enumerate(NAMES):
        m = cls == c
        row = dict(target=name, share_of_targets=float(m.mean()), learner=float(L[m].mean()), network_with_the_passage=float(full[m].mean()), network={str(k): float(net[k][m].mean()) for k in KS})
        level = [k for k in KS if row["network"][str(k)] <= row["learner"]]
        row["fewest_tokens_at_which_the_network_is_level_with_the_learner"] = min(level) if level else None
        res["classes"].append(row)
    level = [k for k in KS if res["all"]["network"][str(k)] <= res["all"]["learner"]]
    res["all"]["fewest_tokens_at_which_the_network_is_level_with_the_learner"] = min(level) if level else None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "network_by_near_window.json").write_text(json.dumps(res, indent=1) + "\n")
    print("all: learner %.2f, network with the passage %.2f" % (res["all"]["learner"], res["all"]["network_with_the_passage"]), {k: round(v, 2) for k, v in res["all"]["network"].items()})
    for r in res["classes"]:
        print("%-30s %.2f learner %.2f passage %.2f" % (r["target"], r["share_of_targets"], r["learner"], r["network_with_the_passage"]), {k: round(v, 2) for k, v in r["network"].items()}, "level at", r["fewest_tokens_at_which_the_network_is_level_with_the_learner"])


if __name__ == "__main__":
    main()
