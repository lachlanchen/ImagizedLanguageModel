"""Source-only optical reference lookup for the Chen Changzhi Shuowen edition."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
import torch.nn.functional as F

from ilm.seal_gloss import canonical, optical


class SealEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for width in (24, 48, 80):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
            channels = width
        self.features = nn.Sequential(*layers)
        self.output = nn.Linear(channels * 3 * 3, 96)

    def forward(self, image):
        grid = F.adaptive_avg_pool2d(self.features(image), (3, 3))
        return F.normalize(self.output(grid.flatten(1)), dim=-1)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dots(matrix, vector):
    return np.einsum("ij,j->i", matrix, vector, dtype=np.float64, optimize=False)


def rotations(heads):
    def rank(head):
        return hashlib.sha256(("seal-shuffled-v1|" + head).encode()).hexdigest(), head
    ordered = sorted(set(heads), key=rank)
    return dict(zip(ordered, ordered[1:] + ordered[:1]))


class SealReader:
    @classmethod
    def load(cls, directory="models/seal_gloss_reader"):
        root = Path(directory)
        release = json.loads((root / "fit.json").read_text())
        for name, expected in release["files"].items():
            if digest(root / name) != expected:
                raise ValueError(f"Invalid model file {name}")
        with gzip.open(root / "dictionary.json.gz", "rt") as stream:
            data = json.load(stream)
        encoder = SealEncoder()
        encoder.load_state_dict(load_file(root / "encoder.safetensors"))
        with np.load(root / "gallery.npz", allow_pickle=False) as arrays:
            return cls(encoder, data, arrays["bits"], arrays["optical"], arrays["learned"])

    def __init__(self, encoder, data, bits, fixed_vectors, embeddings):
        self.encoder = encoder.eval()
        self.rows = data["rows"]
        self.entries = data["entries"]
        self.frequency = data["frequency"]
        self.bits = bits
        self.fixed = fixed_vectors
        self.embeddings = embeddings
        if not (len(self.rows) == len(bits) == len(fixed_vectors) == len(embeddings)):
            raise ValueError("Inconsistent gallery lengths")
        self.closed = np.array([r["closed"] for r in self.rows], dtype=bool)
        self.hashes = np.array([r["canonical_sha256"] for r in self.rows])
        self.pixel_counts = np.unpackbits(bits, axis=1).sum(axis=1, dtype=np.int32)
        self.popcounts = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1, dtype=np.uint8)
        self.rotations = {
            "open": rotations(r["head"] for r in self.rows),
            "closed": rotations(r["head"] for r in self.rows if r["closed"]),
        }

    @torch.inference_mode()
    def query_vectors(self, mask):
        tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
        return optical(mask), self.encoder(tensor).numpy()[0]

    def record(self, head, index=None, score=None):
        entry = self.entries[head]
        return {"head": head, "gloss": entry["gloss"], "xu_id": entry["id"],
                "text": entry["text"], "ref": self.rows[index]["ref"] if index is not None else None,
                "visual_head": self.rows[index]["head"] if index is not None else None, "score": score}

    def read(self, image):
        mask = canonical(image)
        names = ("learned", "optical", "pixel", "shuffled")
        empty = dict.fromkeys(("head", "gloss", "xu_id", "text", "ref", "visual_head", "score"))
        if not mask.any():
            return {"status": "empty", "excluded": 0, "arms": {
                key: empty.copy() for key in [f"{scope}_{name}" for scope in ("closed", "open") for name in names] + ["frequency"]}}
        allow = self.hashes != hashlib.sha256(mask.tobytes()).hexdigest()
        fixed, embedding = self.query_vectors(mask)
        structural = dots(self.fixed, fixed)
        learned = 0.5 * (structural + dots(self.embeddings, embedding))
        packed = np.packbits(mask)
        intersect = self.popcounts[np.bitwise_and(self.bits, packed)].sum(axis=1, dtype=np.int32)
        pixel = intersect / np.sqrt(np.maximum(1, self.pixel_counts.astype(np.float64) * int(mask.sum())))
        arms = {"frequency": self.record(self.frequency)}
        for scope, eligible in (("open", allow), ("closed", allow & self.closed)):
            candidates = np.flatnonzero(eligible)
            if not len(candidates):
                arms.update({f"{scope}_{name}": empty.copy() for name in names})
                continue
            for name, scores in (("learned", learned), ("optical", structural), ("pixel", pixel)):
                best = int(candidates[np.argmax(scores[candidates])])
                head = self.rows[best]["head"]
                value = float(scores[best])
                arms[f"{scope}_{name}"] = self.record(head, best, value)
                if name == "learned":
                    arms[f"{scope}_shuffled"] = self.record(self.rotations[scope][head], best, value)
        return {"status": "read", "excluded": int((~allow).sum()), "arms": arms}
