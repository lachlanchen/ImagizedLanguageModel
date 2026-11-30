"""Meaning images: a 32x32 field per character, built by counting alone.

For a character c and each of the 1,024 most frequent characters a (the anchors),
the image holds the positive pointwise mutual information of a standing within
two positions of c. One pass over the text, no gradient step, no label; fields
from two texts merge by adding their counts (Associative.lean, Counts.lean).
"""

import numpy as np

ANCHORS, WINDOW, MIN_COUNT = 1024, 2, 20


def cooccurrence(stream, n_omega, anchors=ANCHORS, window=WINDOW):
    """(counts of each character, anchor ids, co-occurrence counts with the anchors)."""
    s = np.asarray(stream, np.int64)
    counts = np.bincount(s, minlength=n_omega)
    anchor = np.argsort(-counts, kind="stable")[:anchors]
    col = -np.ones(n_omega, np.int64)
    col[anchor] = np.arange(anchors)
    C = np.zeros(n_omega * anchors, np.int64)
    for d in range(1, window + 1):
        for a, b in ((s[:-d], s[d:]), (s[d:], s[:-d])):
            m = col[b] >= 0
            C += np.bincount(a[m] * anchors + col[b[m]], minlength=n_omega * anchors)
    return counts, anchor, C.reshape(n_omega, anchors)


def images(stream, n_omega, min_count=MIN_COUNT):
    """(images float32 (n_omega, 1024), mask of characters that have one, anchors, counts)."""
    counts, anchor, C = cooccurrence(stream, n_omega)
    C = C.astype(np.float64)
    row, colsum, total = C.sum(1, keepdims=True), C.sum(0, keepdims=True), C.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2(C * total / (row * colsum))
    img = np.where(C > 0, np.maximum(pmi, 0.0), 0.0).astype(np.float32)
    has = counts >= min_count
    img[~has] = 0
    return img, has, anchor, counts


def layout(img, anchor):
    """Order of the anchors on the 32x32 grid: columns by the first principal
    component of the anchors' own images, rows within a column by the second."""
    A = img[anchor] - img[anchor].mean(0)
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    pc = A @ vt[:2].T
    order = np.argsort(pc[:, 0])
    grid = np.concatenate([order[i : i + 32][np.argsort(pc[order[i : i + 32], 1])] for i in range(0, len(order), 32)])
    return grid  # image[c][grid].reshape(32, 32) is the picture


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def kmeans(x, k, iters=20, seed=0):
    """Spherical k-means; returns a cluster id per row."""
    rng = np.random.default_rng(seed)
    x = unit(x.astype(np.float32))
    centre = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        lab = (x @ centre.T).argmax(1)
        for j in range(k):
            m = lab == j
            centre[j] = x[m].sum(0) if m.any() else x[rng.integers(len(x))]
        centre = unit(centre)
    return (x @ centre.T).argmax(1)
