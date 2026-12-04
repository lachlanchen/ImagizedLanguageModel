"""Infer an editorial Xu radical and return strictly FIT optical neighbours."""

import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from ilm.seal_gloss import canonical, optical
from ilm.seal_gloss_numpy import Encoder


MODELS = Path(__file__).resolve().parents[1] / "models"
SHARED_ENCODER = MODELS / "seal_gloss_reader/encoder.safetensors"
ENCODER_SHA = "fa196d0aa0b2fb506f7c397d65d9c226eb31f4223ba4453ba56d86e3cc856b63"
REGIONS = (
    (slice(None), slice(0, 3)),
    (slice(None), slice(3, 6)),
    (slice(0, 3), slice(None)),
    (slice(3, 6), slice(None)),
)


def load_encoder(path=SHARED_ENCODER):
    if sha256(Path(path).read_bytes()).hexdigest() != ENCODER_SHA:
        raise ValueError("Different shared seal encoder")
    return Encoder(load_file(path))


def optical_features(fixed):
    """Rows contain scaled global and regional unit optical vectors."""
    fixed = np.asarray(fixed, dtype=np.float64).reshape(-1, 324)
    grid = fixed.reshape(-1, 9, 6, 6)
    parts = [fixed * np.sqrt(0.5)]
    for rows, columns in REGIONS:
        region = grid[:, :, rows, columns].reshape(len(fixed), 162)
        norm = np.linalg.norm(region, axis=1, keepdims=True)
        parts.append(region * np.sqrt(0.125) / np.where(norm == 0, 1, norm))
    return np.concatenate(parts, axis=1)


def classifier_features(learned, optical_rows):
    features = np.concatenate((0.5 * np.atleast_2d(learned), optical_rows), axis=1)
    features[:, 96:420] *= np.sqrt(0.5)
    return features


def neighbors(similarities, canonical_hashes, query_hash):
    eligible = np.flatnonzero(canonical_hashes != query_hash)
    ordered = eligible[np.argsort(-similarities[eligible], kind="stable")[:32]]
    if not len(ordered):
        return ordered, np.empty(0, np.float64)
    weights = np.exp(16 * (similarities[ordered] - similarities[ordered[0]]))
    return ordered, weights / weights.sum()


def radical_distribution(residual, prior, neighboring, temperature, fraction):
    logits = np.log(prior) + residual / temperature
    probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return (1023 * ((1 - fraction) * probs + fraction * neighboring) + prior) / 1024


class Eye:
    def __init__(self, encoder, info, fixed, labels, coefficients, bias, prior):
        self.encoder = encoder
        self.ids = tuple(info["ids"])
        self.hashes = np.array(info["canonical"])
        self.radicals = tuple(info["radicals"])
        self.temperature = info["temperature"]
        self.fraction = info["fraction"]
        self.bank = optical_features(fixed)
        self.labels = labels
        self.coefficients, self.bias, self.prior = coefficients, bias, prior

    @classmethod
    def load(cls, directory=MODELS / "seal_radical_eye"):
        path = Path(directory)
        fit = json.loads((path / "fit.json").read_bytes())
        for name in ("geometry.json.gz", "classifier.npz"):
            if sha256((path / name).read_bytes()).hexdigest() != fit["files"][name]:
                raise ValueError(f"Changed radical estimator asset: {name}")
        with gzip.open(path / "geometry.json.gz") as f:
            info = json.load(f)
        with np.load(path / "classifier.npz", allow_pickle=False) as state:
            return cls(load_encoder(), info, **{k: state[k] for k in state.files})

    def predict(self, jpeg):
        mask = canonical(jpeg)
        records = []
        probs = self.prior
        if mask.any():
            optical_row = optical_features(optical(mask))[0]
            features = classifier_features(self.encoder(mask), optical_row[None])[0]
            scores = self.bank @ optical_row
            order, weights = neighbors(
                scores, self.hashes, sha256(mask.tobytes()).hexdigest()
            )
            nearby = (
                np.bincount(self.labels[order], weights, minlength=len(self.prior))
                if len(order)
                else self.prior
            )
            probs = radical_distribution(
                features @ self.coefficients + self.bias,
                self.prior,
                nearby,
                self.temperature,
                self.fraction,
            )
            records = [
                dict(id=self.ids[i], similarity=float(scores[i]), weight=float(w))
                for i, w in zip(order, weights)
            ]
        return dict(
            radicals=dict(zip(self.radicals, map(float, probs))),
            neighbors=records,
            nearest_id=records[0]["id"] if records else None,
        )
