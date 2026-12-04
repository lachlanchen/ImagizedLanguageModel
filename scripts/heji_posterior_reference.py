"""Independent dense Markov reference for the finite, observed Heji sign lines."""

from dataclasses import dataclass

import numpy as np


def transition_from_counts(prior, counts):
    """Construct T directly from raw row counts, including zero-count rows."""
    matrix = np.array(counts, dtype=np.float64, copy=True, order="C")
    if matrix.shape != (len(prior), len(prior)) or np.any(matrix < 0):
        raise ValueError("Invalid directed count table")
    denominator = matrix.sum(axis=1) + 8
    matrix += 8 * prior
    matrix /= denominator[:, None]
    return matrix


@dataclass
class DenseTrace:
    forward: np.ndarray
    backward: np.ndarray
    scales: np.ndarray
    posterior: np.ndarray

    @property
    def log_partition(self):
        return float(np.log(self.scales).sum())


def dense_trace(transition, prior, evidence):
    """Use a row-stochastic transition, unit terminal mass and the forward scales."""
    if evidence.ndim != 2 or evidence.shape[1] != len(prior):
        raise ValueError("Expected one likelihood vector per site")
    n, _ = evidence.shape
    left = np.empty(evidence.shape, dtype=np.float64)
    right = np.ones_like(left)
    scales = np.empty(n, dtype=np.float64)
    for i, e in enumerate(evidence):
        incoming = prior if i == 0 else left[i - 1] @ transition
        left[i] = incoming * e
        scales[i] = left[i].sum()
        if not (0 < scales[i] < np.inf):
            raise ValueError("Zero or nonfinite line weight")
        left[i] /= scales[i]
    for i in range(n - 2, -1, -1):
        right[i] = (transition @ (evidence[i + 1] * right[i + 1])) / scales[i + 1]
    posterior = left * right
    posterior /= posterior.sum(axis=1, keepdims=True)
    return DenseTrace(left, right, scales, posterior)


def pair_checks(transition, evidence, trace, cut, block=128, *, site_target=None):
    """Recount every adjacent-state pair at one cut without a second full square array."""
    k = transition.shape[0]
    rows, cols = np.zeros(k), np.zeros(k)
    exit_weight = evidence[cut + 1] * trace.backward[cut + 1] / trace.scales[cut + 1]
    for start in range(0, k, block):
        end = min(start + block, k)
        pairs = transition[start:end] * trace.forward[cut, start:end, None] * exit_weight
        rows[start:end] = pairs.sum(axis=1)
        cols += pairs.sum(axis=0)
    target = trace.posterior if site_target is None else site_target
    return dict(
        row_max_error=float(np.max(np.abs(rows - target[cut]))),
        column_max_error=float(np.max(np.abs(cols - target[cut + 1]))),
        total_error=float(abs(rows.sum() - 1)),
    )


def enumerate_paths(transition, prior, evidence):
    """Explicit complete-path sum for small fixtures only."""
    from itertools import product

    n, k = evidence.shape
    if n * k == 0 or k**n > 500_000:
        raise ValueError("Fixture path count outside enumeration range")
    z = 0.0
    sites = np.zeros((n, k))
    pairs = np.zeros((n - 1, k, k))
    for path in product(range(k), repeat=n):
        w = prior[path[0]] * evidence[0, path[0]]
        for i in range(1, n):
            w *= transition[path[i - 1], path[i]] * evidence[i, path[i]]
        z += w
        for i, a in enumerate(path):
            sites[i, a] += w
            if i:
                pairs[i - 1, path[i - 1], a] += w
    return z, sites / z, pairs / z


def dense_from_edges(prior, row, col, counts):
    """Build the dense transition in one square allocation from unique raw edges."""
    totals = np.bincount(row, weights=counts, minlength=len(prior))
    transition = np.empty((len(prior), len(prior)), dtype=np.float64)
    transition[:] = 8 * prior
    transition[row, col] += counts
    transition /= (totals + 8)[:, None]
    return transition


def dense_posterior(transition, prior, optical):
    """Dense timed path. Retain the forward table, overwrite it on the return sweep."""
    e = optical / prior
    out = np.empty_like(e)
    for i in range(len(e)):
        incoming = prior if i == 0 else out[i - 1] @ transition
        out[i] = incoming * e[i]
        out[i] /= out[i].sum()
    right = np.ones_like(prior)
    for i in reversed(range(len(e))):
        out[i] *= right
        out[i] /= out[i].sum()
        if i:
            right = transition @ (e[i] * right)
            right /= right.sum()
    return out
