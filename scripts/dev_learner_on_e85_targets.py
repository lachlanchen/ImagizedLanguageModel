"""Development, not a registered test: where the counting learner stands on the very targets that E85 scores the
released network on, by what the passage holds of each target.

E85 gives the network's loss on eight targets of 800 cases of its own text with the passage in order (A), with only the
16 or 64 tokens before the first target (N16, N64), and with the far part shuffled token by token (S16) or in pieces of
eight (P16). E74's learner read the same tokens in its one pass and its per-token bits are kept (data/e74/bits.npy, on
this machine). This script sets the two side by side on the same targets and splits the targets by what stands earlier
in their passage:

    new        the target token does not occur earlier in the passage
    seen       it occurs, but never straight after the token that stands before the target
    pair       it occurs straight after that token
    triple     it occurs straight after the two tokens that stand before the target

It reads frozen arrays and trains nothing. The classes are chosen by the target, so a class's loss is not comparable
across classes; within a class every column is scored on the same targets.

    python3 scripts/dev_learner_on_e85_targets.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E85 = ROOT / "references/evidence/e85_shuffled_far_context"
OUT = ROOT / "references/evidence/learner_against_network_by_target"
NAMES = ("new in the passage", "seen, not after this token", "seen after this token", "seen after these two tokens")


def main():
    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    s0 = info["slice_start"]
    T = np.asarray(np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[s0:], np.int64)
    bits = np.load(ROOT / "data/e74/bits.npy", mmap_mode="r")
    Z = np.load(E85 / "own_bits.npz")
    cases = Z["cases"]
    net = dict(A=Z["A_0"], N16=Z["N16_0"], N64=Z["N64_0"],
               S16=np.stack([Z[f"S16_{o}"] for o in range(4)]).mean(0), P16=np.stack([Z[f"P16_{o}"] for o in range(4)]).mean(0),
               S16_four=-np.log2(np.mean(2.0 ** -np.stack([Z[f"S16_{o}"] for o in range(4)]).astype(np.float64), 0)),
               P16_four=-np.log2(np.mean(2.0 ** -np.stack([Z[f"P16_{o}"] for o in range(4)]).astype(np.float64), 0)))
    n, J = net["A"].shape
    cls, L, far_only = np.zeros((n, J), int), np.zeros((n, J)), np.zeros((n, J), bool)
    for i, (s, t0) in enumerate(cases):
        for j in range(J):
            p = s + t0 + j
            L[i, j] = bits[s0 + p]
            past, tgt = T[s:p], T[p]
            occ = np.flatnonzero(past == tgt)
            if len(occ):
                o1, o2 = occ[occ > 0], occ[occ > 1]
                pair = bool(np.any(past[o1 - 1] == T[p - 1]))
                triple = bool(np.any((past[o2 - 1] == T[p - 1]) & (past[o2 - 2] == T[p - 2])))
                cls[i, j] = 3 if triple else 2 if pair else 1
                far_only[i, j] = occ.max() < t0 - 16
    cols = dict(learner=L, **net)
    res = dict(note="development; E74's learner and the released network on the same targets of E85's own text; bits per token",
               cases=int(n), targets=int(n * J), all={k: float(v.mean()) for k, v in cols.items()}, classes=[])
    gap = float((L - net["A"]).mean())
    res["learner_minus_network_in_order"] = gap
    res["share_of_far_context_worth_the_learner_recovers"] = float((net["N16"].mean() - L.mean()) / (net["N16"].mean() - net["A"].mean()))
    for c, name in enumerate(NAMES):
        m = cls == c
        res["classes"].append(dict(target=name, share_of_targets=float(m.mean()), bits={k: float(v[m].mean()) for k, v in cols.items()},
                                   learner_minus_N16=float((L[m] - net["N16"][m]).mean()),
                                   bits_of_the_gap=float(((L - net["A"]) * m).mean()), share_of_the_gap=float(((L - net["A"]) * m).mean() / gap)))
    m = (cls >= 1) & far_only
    res["seen_only_in_the_far_part"] = dict(share_of_targets=float(m.mean()), bits={k: float(v[m].mean()) for k, v in cols.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e85_targets_e74_learner.json").write_text(json.dumps(res, indent=1) + "\n")
    print("all", {k: round(v, 3) for k, v in res["all"].items()})
    for r in res["classes"]:
        print("%-30s %.3f" % (r["target"], r["share_of_targets"]), {k: round(v, 2) for k, v in r["bits"].items()}, "gap share", round(r["share_of_the_gap"], 3))
    print("seen only far", round(res["seen_only_in_the_far_part"]["share_of_targets"], 3), {k: round(v, 2) for k, v in res["seen_only_in_the_far_part"]["bits"].items()})


if __name__ == "__main__":
    main()
