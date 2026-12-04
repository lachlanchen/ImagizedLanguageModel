"""Check the registered adjacent-sign scoring routines with synthetic CPU tensors."""

import hashlib
import inspect
import json
import math

import numpy as np
import torch

from ilm.visual_lm.obimd_pair_writer import learned_blocks, summarize


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(u, v, left, right):
    """Dense float64 reference, using log-sum-exp rather than torch softmax."""
    conditional = v + np.einsum("ik,jk->ij", left, right, optimize=False)
    log_joint = (
        u[:, None] - np.logaddexp.reduce(u)
        + conditional - np.logaddexp.reduce(conditional, axis=1)[:, None]
    )
    return np.exp(log_joint)


def check_case(inputs, chunks):
    n = len(inputs[0])
    labels = [f"fixture-{i:04d}" for i in range(n)]
    u, v, left, right = inputs
    p = reference(*inputs)
    total = float(p.sum())
    marginal = [p.sum(axis=1), p.sum(axis=0)]
    ranked = np.argsort(-p.ravel(), kind="stable")[:5]
    pairs = [[labels[k // n], labels[k % n]] for k in ranked]
    order = [np.argsort(-m, kind="stable")[:5] for m in marginal]
    marg_labels = [[labels[k] for k in indices] for indices in order]
    m = tuple(int(indices[0]) for indices in order)
    joint_best = tuple(map(int, np.unravel_index(ranked[0], p.shape)))
    tensors = tuple(torch.from_numpy(x) for x in inputs)
    max_cell_error = 0.0
    max_log_error = 0.0
    for size in chunks:
        blocks = list(learned_blocks(*tensors, chunk_size=size))
        actual = np.concatenate([block for _, block in blocks])
        report = summarize(blocks, labels)
        require(np.allclose(actual, p, rtol=2e-13, atol=0.0), "Joint matrix differs")
        require([q["labels"] for q in report["top_pairs"]] == pairs, "Pair order differs")
        require(report["topk"] == marg_labels, "Marginal order differs")
        expected_logs = np.log(
            np.concatenate([p.ravel()[ranked]] + [marg[idx] for marg, idx in zip(marginal, order)])
            / total
        )
        actual_logs = np.concatenate([
            [q["logp"] for q in report["top_pairs"]], *report["topk_logp"]
        ])
        max_log_error = max(max_log_error, float(np.max(np.abs(actual_logs - expected_logs))))
        max_cell_error = max(max_cell_error, float(np.max(np.abs(actual - p))))
    require(abs(total - 1) < 2e-13 and max_log_error < 2e-13, "Normalization or logs differ")

    # These log odds compare sign 0 to every other sign at both positions.
    logp = np.log(p)
    crossed = logp - logp[:, :1] - logp[:1, :] + logp[0, 0]
    contrast = np.einsum("ik,jk->ij", left - left[0], right - right[0], optimize=False)
    odds_error = float(np.max(np.abs(crossed - contrast)))
    require(odds_error < 2e-13, "Crossed log odds differ from embedding contrasts")
    return dict(
        labels=n, pairs=n*n, chunks=chunks, mass=total,
        best_pair=joint_best, marginal_pair=m, best_mass=float(p[joint_best]),
        marginal_pair_mass=float(p[m]), pair_regret=float(p[joint_best] - p[m]),
        max_cell_discrepancy=max_cell_error, max_report_log_discrepancy=max_log_error,
        max_cross_odds_discrepancy=odds_error,
    )


def main():
    torch.set_num_threads(1)
    rng = np.random.Generator(np.random.PCG64(2309))
    n = 512
    random_inputs = (
        rng.normal(size=n), rng.normal(size=n),
        rng.normal(scale=0.5, size=(n, 16)), rng.normal(scale=0.5, size=(n, 16)),
    )
    random_case = check_case(random_inputs, [1, 37, 64, n])
    # A positive softmax law near the sharp half-regret limit. Nearly all of
    # row zero goes to column one, and the other rows favor column zero.
    v = np.log([1., 1e-5, 1e-5])
    left = np.zeros((3, 16))
    right = np.zeros((3, 16))
    left[0, 0] = 1.
    right[:, 0] = np.log([1e-5, 1., 1e-5]) - v
    sparse = check_case((np.log([0.49, 0.255, 0.255]), v, left, right), [1, 2, 3])
    require(sparse["best_pair"] == (0, 1) and sparse["marginal_pair"] == (0, 0)
            and sparse["pair_regret"] > 0.489, "Expected finite-logit failure missing")
    tied = check_case((np.zeros(8), np.zeros(8), np.zeros((8, 16)), np.zeros((8, 16))), [1, 3, 8])

    # Two equipredicted hypotheses. Lower index wins the predicted tie even
    # though it has lower reference probability, attaining the regret bound.
    truth = np.array([0.45, 0.55])
    errors = -np.log(truth)
    width = float(np.ptp(errors))
    bound = math.expm1(width) / (math.exp(width) + 1)
    regret = float(truth[1] - truth[0])
    require(abs(bound - regret) < 1e-15, "Sharp log-score bound missing")
    funcs = {f.__name__: hashlib.sha256(inspect.getsource(f).encode()).hexdigest()
             for f in (learned_blocks, summarize)}
    print(json.dumps(dict(
        scope="Synthetic CPU scores; actual learned_blocks and summarize; no corpus rows or weights.",
        numpy=np.__version__, torch=torch.__version__, seed=2309, compatibility_rank=16,
        function_sha256=funcs, dense=random_case, finite_logit_failure=sparse, ties=tied,
        two_hypothesis_approximation=dict(log_error_range=width, bound=bound, regret=regret),
    ), indent=2) + "\n", end="")


if __name__ == "__main__":
    main()
