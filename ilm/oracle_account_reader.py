"""Read an ordered strip of boxed OBIMD signs from one optical view."""
from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
from scipy import sparse
import torch
from torch import nn


VIEWS = ("facsimile", "rubbing")
METHODS = ("optical", "context", "reverse", "bag")


def cells_from_png(raw):
    with Image.open(BytesIO(raw)) as image:
        if image.height != 64 or image.width < 64 or image.width % 64:
            raise ValueError("Supply a 64-pixel-high strip of 64-pixel cells")
        grid = np.asarray(image.convert("L"))
    return np.ascontiguousarray(grid.reshape(64, -1, 64).transpose(1, 0, 2))


def pixels(cells, view):
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view}")
    x = cells.astype(np.float32)
    if view == "facsimile":
        return 1 - x / 255
    low, high = np.percentile(cells, (10, 95), axis=(1, 2), keepdims=True).astype(np.float32)
    flat = low == high
    low = np.where(flat, cells.min(axis=(1, 2), keepdims=True), low)
    high = np.where(flat, cells.max(axis=(1, 2), keepdims=True), high)
    return np.clip((x - low) / np.maximum(high - low, 1e-6), 0, 1)


class SignNet(nn.Sequential):
    def __init__(self, classes):
        stages = []
        channels = 1
        for width in (32, 64, 96):
            stages.extend([nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU()])
            channels = width
        super().__init__(*stages, nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                         nn.Linear(96 * 16, 192), nn.ReLU(), nn.Linear(192, classes))


class Language:
    def __init__(self, frequencies, counts):
        self.prior = frequencies.astype(np.float64) / frequencies.sum()
        totals = np.asarray(counts.sum(axis=1)).ravel() + 8
        self.backoff = 8 / totals
        self.observed = counts.multiply(1 / totals[:, None]).tocsr()
        self.incoming = self.observed.T.tocsr()

    def posterior(self, optical):
        evidence = optical / self.prior
        alpha = np.empty_like(evidence)
        incoming = self.prior
        for i, observation in enumerate(evidence):
            weights = incoming * observation
            alpha[i] = weights / weights.sum()
            incoming = self.incoming @ alpha[i] + self.prior * (self.backoff @ alpha[i])
        beta = np.ones_like(self.prior)
        result = np.empty_like(alpha)
        for i in range(len(alpha) - 1, -1, -1):
            weights = alpha[i] * beta
            result[i] = weights / weights.sum()
            future = evidence[i] * beta
            beta = self.observed @ future + self.backoff * (self.prior @ future)
            beta /= beta.sum()
        return result

    def all_orders(self, q, hashes):
        order = sorted(range(len(hashes)), key=hashes.__getitem__)
        sorted_rows = self.posterior(q[order])
        bag = np.empty_like(sorted_rows)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and hashes[order[i]] == hashes[order[j]]:
                j += 1
            bag[order[i:j]] = sorted_rows[i:j].mean(axis=0)
            i = j
        return dict(optical=q, context=self.posterior(q), reverse=self.posterior(q[::-1])[::-1], bag=bag)


class Reader:
    def __init__(self, network, labels, readings, language):
        self.network = network.eval()
        self.labels = labels
        self.readings = readings
        self.language = language

    @classmethod
    def load(cls, directory="models/oracle_account_reader"):
        folder = Path(directory)
        fit = json.loads((folder / "fit.json").read_bytes())
        for name, digest in fit["files"].items():
            if sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed model file {name}")
        with gzip.open(folder / "labels.json.gz", "rt") as stream:
            entries = json.load(stream)
        labels = [entry["id"] for entry in entries]
        frequency = np.array([entry["frequency"] for entry in entries])
        network = SignNet(len(labels))
        network.load_state_dict(load_file(str(folder / "signs.safetensors")))
        return cls(network, labels, [entry["readings"] for entry in entries],
                   Language(frequency, sparse.load_npz(folder / "transitions.npz")))

    @torch.inference_mode()
    def _optical(self, cells, view):
        x = pixels(cells, view)
        logits = self.network(torch.from_numpy(x[:, None])).double()
        q = logits.softmax(1).numpy()
        q[np.ptp(cells, axis=(1, 2)) == 0] = self.language.prior
        return q

    def optical(self, png, view):
        return self._optical(cells_from_png(png), view)

    def analyze(self, png, view):
        cells = cells_from_png(png)
        hashes = [sha256(cell.tobytes()).digest() for cell in cells]
        return self.language.all_orders(self._optical(cells, view), hashes)

    def summarize(self, distribution):
        winners = distribution.argmax(axis=1)
        return dict(ids=[self.labels[i] for i in winners],
                    confidence=distribution.max(axis=1).tolist(),
                    digest=sha256(distribution.astype("<f8").tobytes()).hexdigest())
