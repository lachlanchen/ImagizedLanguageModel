"""Estimate the gain in human-reference agreement from editing a pictured sentence."""

from dataclasses import dataclass
from math import log1p

import numpy as np
import torch
from torch.nn import functional as F

from ilm.visual_lm.context_span_writer import FIELDS, optical
from ilm.visual_lm.standalone_sentence import difference


@dataclass(frozen=True)
class ProposalSet:
    candidates: tuple
    winner: tuple
    features: np.ndarray
    logp: np.ndarray


def contains(words, phrase):
    if not phrase:
        return False
    return any(
        words[i : i + len(phrase)] == phrase
        for i in range(len(words) - len(phrase) + 1)
    )


class PageInk:
    """Context-independent optical vectors for the actual word images on this page."""

    def __init__(self, net, palette):
        keys = list(palette)
        raw = torch.from_numpy(np.stack([optical(palette[k]) for k in keys]))
        eye = F.linear(raw, net.eye_weight, net.eye_bias).tanh().numpy()
        self.vectors = dict(zip(keys, eye, strict=True))
        self.empty = np.zeros(eye.shape[1], dtype=eye.dtype)

    def mean(self, words):
        if not words:
            return self.empty
        return np.mean([self.vectors[w] for w in words], axis=0)


def change_features(page, ink, answer, logp, keep_logp, rank):
    source = page.sentence
    left, end, inserted = difference(source, answer)
    removed = source[left:end]
    right = len(source) - end
    features = [
        logp,
        keep_logp,
        logp - keep_logp,
        log1p(rank),
        log1p(len(answer)),
        log1p(len(source)),
        log1p(len(inserted)),
        log1p(len(removed)),
        left / len(source),
        right / len(source),
        left == 0,
        right == 0,
        not removed,
        not inserted,
        contains(source, page.title),
        contains(answer, page.title),
    ]
    for field in FIELDS:
        words = getattr(page, field)
        present = set(words)
        features.extend(
            [
                contains(words, inserted),
                contains(words, removed),
                sum(w in present for w in inserted) / max(1, len(inserted)),
                sum(w in present for w in removed) / max(1, len(removed)),
            ]
        )
    # Unchanged neighbours distinguish expanding an existing name from deleting it.
    before = source[max(0, left - 1) : left]
    after = source[end : end + 1]
    return np.concatenate(
        [
            features,
            ink.mean(removed),
            ink.mean(inserted),
            ink.mean(before),
            ink.mean(after),
            ink.mean(page.title),
        ]
    )


@torch.inference_mode()
def proposals(net, page, palette):
    prepared = net.prepare(page, palette)
    winner, candidates = net.write(prepared)
    tables = net.log_tables(prepared)
    logp = np.array(
        [
            net.surface_score(
                tables, net.route_ids(prepared, c), c == page.sentence
            ).item()
            for c in candidates
        ]
    )
    if candidates[0] != page.sentence or candidates[int(np.argmax(logp))] != winner:
        raise ValueError("Proposal order or scores differ from the frozen writer")
    ranks = np.argsort(np.argsort(-logp, kind="stable"))
    ink = PageInk(net, palette)
    features = np.stack(
        [
            change_features(page, ink, c, logp[i], logp[0], ranks[i])
            for i, c in enumerate(candidates)
        ]
    )
    features[0] = 0
    return ProposalSet(candidates, winner, features, logp)


@dataclass(frozen=True)
class EditUtility:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, X, y, w):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.asarray(w, dtype=np.float64)
        if X.ndim != 2 or not X.size or y.shape != (len(X),) or w.shape != y.shape:
            raise ValueError(
                "Expected one signed label and one weight per candidate row"
            )
        if not np.isfinite(X).all() or not np.isin(y, [-1, 0, 1]).all():
            raise ValueError("Invalid fit features or signed labels")
        if not np.isfinite(w).all() or np.any(w < 0) or not w.sum() > 0:
            raise ValueError("Invalid candidate weights")
        w = w / w.sum()
        mean = w @ X
        centered = X - mean
        scale = np.sqrt(w @ (centered * centered))
        # A constant column's roundoff after weighted centering is not a predictor.
        constant = np.ptp(X[w > 0], axis=0) == 0
        scale[constant] = 1
        Z = centered / scale
        intercept = float(w @ y)
        gram = (Z.T * w) @ Z + 0.01 * np.eye(X.shape[1])
        coef = np.linalg.solve(gram, Z.T @ (w * (y - intercept)))
        coef[constant] = 0
        return cls(mean, scale, coef, intercept)

    def scores(self, proposal):
        values = (
            (proposal.features - self.mean) / self.scale
        ) @ self.coef + self.intercept
        values[0] = 0  # The true utility of keeping, relative to itself.
        return values

    def choose(self, proposal, restricted=False):
        values = self.scores(proposal)
        if restricted:
            i = proposal.candidates.index(proposal.winner)
            return proposal.winner if values[i] > 0 else proposal.candidates[0]
        return proposal.candidates[int(np.argmax(values))]

    def save(self, path):
        with open(path, "wb") as f:
            np.savez(
                f,
                mean=self.mean,
                scale=self.scale,
                coef=self.coef,
                intercept=np.float64(self.intercept),
                version=np.int64(1),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            mean, scale, coef = (f[k] for k in ("mean", "scale", "coef"))
            intercept = float(f["intercept"].item())
            if (
                f["version"].item() != 1
                or mean.ndim != 1
                or not mean.size
                or scale.shape != mean.shape
                or coef.shape != mean.shape
                or not all(np.isfinite(v).all() for v in (mean, scale, coef, intercept))
                or np.any(scale <= 0)
            ):
                raise ValueError("Invalid edit-utility checkpoint")
            return cls(mean, scale, coef, intercept)
