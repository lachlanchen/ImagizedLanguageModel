#!/usr/bin/env python3
"""E82 (references/far_window_readings_protocol.md): what a second reading of the far image tells.

The superposed image of the signs that stand 16 to 64 back (a count for each kind by topic) is read four
ways as a model of the kind of the next sign: linearly, with squares, quadratically, and by a small network.
The differences say how much of what far signs tell lies in pairs once many of them are taken together.

    python3 scripts/e82_far_window_readings.py check    # the estimator on a synthetic stream of known structure
    python3 scripts/e82_far_window_readings.py run      # every window, saved as it finishes
    python3 scripts/e82_far_window_readings.py          # assemble result.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

EVID = ROOT / "references/evidence/e82_far_window_readings"
TURNS = 6
FIT_END = 1 << 28
BLOCK, BLOCKS, BATCH, STEPS = 1 << 16, 512, 4096, 8192  # the first check (256 blocks, 4,096 steps) recovered 75% of the planted difference; the number of steps was doubled as the protocol allows (check_first.json)
SCORE = (281018368, 285212672)
REACH = 64
WINDOWS = {"2": [16, 24], "4": list(range(16, 20)), "8": list(range(16, 24)), "16": list(range(16, 32)), "32": list(range(16, 48)), "49": list(range(16, 65))}
NETWORK = ("2", "49")
STEP, HIDDEN, SCALE_FLOOR = 0.002, 256, 0.05


def kinds(total):
    """The kind by topic of every token of the stream (uint16): the first TURNS turns of its path in the tree by
    likeness built from far company, as in the frozen development measurement and E81."""
    from ilm import mixer
    from measure_interactions_by_distance import far_vectors

    n = json.loads((ROOT / "data/e65/tokens.json").read_text())["signs"]
    first = np.load(ROOT / "data/minimind/train_tokens.npy").astype(np.int64)
    counts = np.bincount(first, minlength=n)
    tree = mixer.tree_by_likeness(counts, far_vectors(first, n))
    bit, length = tree["bit"], tree["length"]
    code = np.zeros(n, np.int64)
    for d in range(TURNS):
        code = code * 2 + np.where(length > d, bit[:, d], 0)
    names, kind_of = np.unique(code * 64 + np.minimum(length, TURNS), return_inverse=True)
    ids = np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")
    stream = np.empty(total, np.uint16)
    chunk = 1 << 24
    for a in range(0, total, chunk):
        stream[a : a + chunk] = kind_of[np.asarray(ids[a : min(a + chunk, total)])]
    return stream, len(names)


def image(stream, a, K, window):
    """For the positions a <= t < a + BLOCK: the count, kind by kind, of the signs at the distances of `window`
    before t (float32, BLOCK x K), and the kind at t."""
    seg = np.asarray(stream[a - REACH : a + BLOCK]).astype(np.int64)
    u = np.arange(REACH, REACH + BLOCK)
    if window == list(range(window[0], window[-1] + 1)):
        C = np.zeros((len(seg) + 1, K), np.int32)
        hot = np.zeros((len(seg), K), np.int32)
        hot[np.arange(len(seg)), seg] = 1
        np.cumsum(hot, 0, out=C[1:])
        n = C[u - window[0] + 1] - C[u - window[-1]]
    else:
        n = np.zeros((BLOCK, K), np.int32)
        for d in window:
            n[np.arange(BLOCK), seg[u - d]] += 1
    return n.astype(np.float32), seg[u]


def fit_blocks(end, blocks=BLOCKS, seed=1):
    rng = np.random.default_rng(seed)
    return [int(a) for a in rng.integers(REACH, end - BLOCK, blocks)]


class Readings:
    """The readings of one window, trained together on the same positions."""

    def __init__(self, K, network, steps=STEPS, names=("linear", "squares", "quadratic")):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.torch, self.K, self.steps = torch, K, steps
        iu = np.triu_indices(K)
        self.iu = (torch.from_numpy(iu[0]), torch.from_numpy(iu[1]))
        width = {"linear": K, "squares": 2 * K, "quadratic": K + len(iu[0])}
        self.models = {name: torch.nn.Linear(width[name], K) for name in names}
        for m in self.models.values():
            torch.nn.init.zeros_(m.weight)
            torch.nn.init.zeros_(m.bias)
        if network:
            self.models["network"] = torch.nn.Sequential(torch.nn.Linear(K, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, K))
        self.opt = {name: torch.optim.Adam(m.parameters(), lr=STEP) for name, m in self.models.items()}
        self.step = 0
        self.mean = self.scale = None
        self.unigram = np.zeros(K)

    def scale_from(self, n):
        self.mean = n.mean(0)
        self.scale = np.maximum(n.std(0), SCALE_FLOOR)

    def inputs(self, n):
        torch = self.torch
        z = torch.from_numpy((n - self.mean) / self.scale)
        out = {"linear": z, "network": z}
        if "squares" in self.models:
            out["squares"] = torch.cat([z, z * z], 1)
        if "quadratic" in self.models:
            out["quadratic"] = torch.cat([z, z[:, self.iu[0]] * z[:, self.iu[1]]], 1)
        return out

    def learn(self, n, y, seed):
        """One block: its positions in a random order, in minibatches."""
        torch = self.torch
        self.unigram += np.bincount(y, minlength=self.K)
        order = np.random.default_rng(seed).permutation(len(y))
        for b in range(0, len(y), BATCH):
            if self.step >= self.steps:
                return
            sel = order[b : b + BATCH]
            x = self.inputs(n[sel])
            t = torch.from_numpy(y[sel])
            for name, m in self.models.items():
                for g in self.opt[name].param_groups:
                    g["lr"] = STEP * (1 - self.step / self.steps)
                self.opt[name].zero_grad()
                torch.nn.functional.cross_entropy(m(x[name]), t).backward()
                self.opt[name].step()
            self.step += 1

    def losses(self, n, y):
        """Mean loss of each reading over the positions given, bits a sign."""
        torch = self.torch
        out = {name: 0.0 for name in self.models}
        with torch.no_grad():
            for b in range(0, len(y), 1 << 14):
                x = self.inputs(n[b : b + (1 << 14)])
                t = torch.from_numpy(y[b : b + (1 << 14)])
                for name, m in self.models.items():
                    out[name] += float(torch.nn.functional.cross_entropy(m(x[name]), t, reduction="sum")) / np.log(2)
        out = {name: v / len(y) for name, v in out.items()}
        p = (self.unigram + 0.5) / (self.unigram.sum() + 0.5 * self.K)
        out["none"] = float(-np.log2(p[y]).mean())
        return out


def measure(stream, K, window, network, fit_end, score, steps=STEPS, blocks=None, names=("linear", "squares", "quadratic"), log=None):
    R = Readings(K, network, steps, names)
    blocks = blocks or fit_blocks(fit_end)
    first = np.concatenate([image(stream, a, K, window)[0] for a in blocks[:4]])
    R.scale_from(first)
    del first
    t = time.time()
    for k, a in enumerate(blocks):
        n, y = image(stream, a, K, window)
        R.learn(n, y, seed=1000 + k)
        if log and (k + 1) % 32 == 0:
            log(f"  block {k + 1}/{len(blocks)} step {R.step} {time.time() - t:.0f}s")
        if R.step >= steps:
            break
    per = []
    for a in range(score[0], score[1], BLOCK):
        n, y = image(stream, a, K, window)
        per.append(R.losses(n, y))
    return {name: [p[name] for p in per] for name in per[0]}, R


def summary(per):
    """Means, and differences between readings with standard errors over the blocks scored."""
    mean = {k: float(np.mean(v)) for k, v in per.items()}

    def diff(a, b):
        d = np.array(per[a]) - np.array(per[b])
        return dict(bits=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))))

    out = dict(loss=mean, linear_tells=diff("none", "linear"), squares_add=diff("linear", "squares"), unlike_products_add=diff("squares", "quadratic"),
               quadratic_adds=diff("linear", "quadratic"))
    out["quadratic_share"] = out["quadratic_adds"]["bits"] / out["linear_tells"]["bits"]
    if "network" in per:
        out["network_adds"] = diff("linear", "network")
        out["network_share"] = out["network_adds"]["bits"] / out["linear_tells"]["bits"]
    return out


# ---------------------------------------------------------------- the check on a synthetic stream

def synthetic(total, K=64, rank=4, alpha=0.09, beta=0.10, seed=7):
    """A stream in which the kind of the next sign has log-probabilities b + alpha A c + beta sum_r G_r (u_r . c)^2,
    c the centred count of the kinds 16 to 64 back: a linear and a quadratic reading of the far image and nothing else.
    Returns the stream and the model's own probabilities of what it drew (to score the truth)."""
    from numba import njit

    rng = np.random.default_rng(seed)
    b = rng.normal(0, 0.5, K)
    A = rng.normal(0, 1, (K, K))
    G = rng.normal(0, 1, (K, rank))
    U = rng.normal(0, 1, (rank, K))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    draws = rng.random(total)

    @njit(cache=False)
    def go(b, A, G, U, draws, alpha, beta):
        n = len(draws)
        K, R = len(b), U.shape[0]
        x = np.zeros(n, np.uint16)
        lp = np.zeros(n)
        c = np.zeros(K)
        m = 49.0 / K
        z = np.zeros(K)
        for t in range(n):
            if t >= 16:
                c[x[t - 16]] += 1.0
            if t >= 65:
                c[x[t - 65]] -= 1.0
            top = -1e30
            for y in range(K):
                z[y] = b[y]
            for k in range(K):
                d = (c[k] - m) * alpha
                if d != 0.0:
                    for y in range(K):
                        z[y] += A[y, k] * d
            for r in range(R):
                s = 0.0
                for k in range(K):
                    s += U[r, k] * (c[k] - m)
                s = s * s * beta
                for y in range(K):
                    z[y] += G[y, r] * s
            for y in range(K):
                if z[y] > top:
                    top = z[y]
            tot = 0.0
            for y in range(K):
                z[y] = np.exp(z[y] - top)
                tot += z[y]
            u = draws[t] * tot
            acc = 0.0
            pick = K - 1
            for y in range(K):
                acc += z[y]
                if u < acc:
                    pick = y
                    break
            x[t] = pick
            lp[t] = np.log2(z[pick] / tot)
        return x, lp

    return go(b, A, G, U, draws, alpha, beta)


def check():
    EVID.mkdir(parents=True, exist_ok=True)
    out = EVID / "check.json"
    if out.exists():
        raise SystemExit("The check has been run: " + out.read_text()[:300])
    if (EVID / "partial.jsonl").exists():
        raise SystemExit("Real positions have been read; the check cannot be repeated")
    t = time.time()
    fit_end, score = 1 << 26, ((1 << 26) + BLOCK, (1 << 26) + BLOCK + (1 << 22))
    x, lp = synthetic(score[1])
    truth = float(-lp[score[0] : score[1]].mean())
    print(f"synthetic stream drawn, {time.time() - t:.0f}s; the model's own loss {truth:.4f} bits", flush=True)
    window = WINDOWS["49"]
    per, _ = measure(x, 64, window, False, fit_end, score, log=lambda s: print(s, flush=True))
    long_blocks = fit_blocks(fit_end, 8 * BLOCKS, seed=2)
    per_long, _ = measure(x, 64, window, False, fit_end, score, steps=8 * STEPS, blocks=long_blocks, names=("linear",), log=lambda s: print(s, flush=True))
    m = {k: float(np.mean(v)) for k, v in per.items()}
    best_linear = float(np.mean(per_long["linear"]))
    planted = best_linear - truth
    found = m["linear"] - m["quadratic"]
    res = dict(truth=truth, none=m["none"], linear=m["linear"], squares=m["squares"], quadratic=m["quadratic"], linear_with_eight_times_the_steps=best_linear,
               linear_tells=m["none"] - m["linear"], planted_difference=planted, found_difference=found, recovered=found / planted,
               linear_above_best=m["linear"] - best_linear, steps=STEPS, step_size=STEP, scale_floor=SCALE_FLOOR, seconds=round(time.time() - t))
    res["passed"] = bool(res["recovered"] >= 0.8 and res["linear_above_best"] <= 0.002)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- the measurement

def run():
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    chk = EVID / "check.json"
    if not chk.exists() or not json.loads(chk.read_text())["passed"]:
        raise SystemExit("Run the check first; it must pass before real positions are read")
    partial = EVID / "partial.jsonl"
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            rec = json.loads(line)
            done[rec["signs"]] = rec
    t = time.time()
    stream, K = kinds(SCORE[1])
    print(f"{K} kinds; stream ready {time.time() - t:.0f}s", flush=True)
    for name, window in WINDOWS.items():
        if name in done:
            continue
        t = time.time()
        per, _ = measure(stream, K, window, name in NETWORK, FIT_END, SCORE, log=lambda s: print(s, flush=True))
        rec = dict(signs=name, window=[window[0], window[-1]] if len(window) > 2 else window, kinds=K, per_block=per, seconds=round(time.time() - t), **summary(per))
        with partial.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(name, json.dumps({k: v for k, v in rec.items() if k != "per_block"}), flush=True)


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    done = {}
    for line in (EVID / "partial.jsonl").read_text().splitlines():
        rec = json.loads(line)
        done[rec["signs"]] = rec
    W = {name: {k: v for k, v in done[name].items() if k != "per_block"} for name in WINDOWS}
    far, two = W["49"], W["2"]
    P = dict(
        a_linear_reading_of_the_far_window_tells_at_least_0p2_bits=bool(far["linear_tells"]["bits"] >= 0.2),
        a_second_reading_adds_between_3_and_30_percent=bool(0.03 <= far["quadratic_share"] < 0.30),
        pair_terms_accumulate=bool(far["quadratic_share"] >= 2 * two["quadratic_share"]),
        unlike_kinds_at_two_signs_squares_at_49=bool(two["unlike_products_add"]["bits"] > two["squares_add"]["bits"] and far["squares_add"]["bits"] > far["unlike_products_add"]["bits"]),
        most_beyond_a_sum_is_in_pairs=bool(far["network_adds"]["bits"] <= 2 * far["quadratic_adds"]["bits"]),
    )
    D = dict(the_learner_is_given_a_quadratic_reading=bool(far["quadratic_share"] >= 0.03),
             a_quadratic_reading_holds_what_the_far_image_holds_beyond_a_sum=bool(P["most_beyond_a_sum_is_in_pairs"]))
    res = dict(protocol="references/far_window_readings_protocol.md", turns=TURNS, fit_end=FIT_END, blocks=BLOCKS, steps=STEPS, score=list(SCORE),
               check=json.loads((EVID / "check.json").read_text()), windows=W, predictions=P, decisions=D)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for name, w in W.items():
        print(name, "linear tells %.4f; squares +%.4f; unlike products +%.4f; quadratic share %.1f%%" % (
            w["linear_tells"]["bits"], w["squares_add"]["bits"], w["unlike_products_add"]["bits"], 100 * w["quadratic_share"]),
            ("; network +%.4f (%.1f%%)" % (w["network_adds"]["bits"], 100 * w["network_share"])) if "network_adds" in w else "")
    print(json.dumps(P, indent=1))
    print(json.dumps(D, indent=1))


if __name__ == "__main__":
    {"check": check, "run": run}.get(sys.argv[1] if len(sys.argv) > 1 else "", assemble)()
