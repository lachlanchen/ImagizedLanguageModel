"""NumPy inference for the released 48-pixel Shuowen seal reader."""

import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from safetensors.numpy import load_file

from ilm.seal_gloss import canonical, optical


FIELDS = ("head", "gloss", "xu_id", "text", "ref", "visual_head")
MODEL_DIR = Path(__file__).resolve().parents[1] / "models/seal_gloss_reader"
FIT_SHA = "7c974229cad6759a582eb3dad821d2d02d2320d5c2519aeab1b61bd41bcae881"


class Encoder:
    def __init__(self, tensors):
        self.blocks = []
        for layer in (0, 4, 8):
            weights = tensors[f"features.{layer}.weight"]
            conv = weights.reshape(weights.shape[0], -1).T
            prefix = f"features.{layer+1}."
            mean, variance, gain, bias = (
                tensors[prefix + key]
                for key in ("running_mean", "running_var", "weight", "bias")
            )
            scale = gain / np.sqrt(variance + np.float32(1e-5))
            self.blocks.append((conv, mean, scale, bias))
        self.output = tensors["output.weight"]
        self.bias = tensors["output.bias"]

    def __call__(self, mask):
        """Map one canonical 48×48 binary mask to a 96-component unit vector."""
        if mask.shape != (48, 48):
            raise ValueError("A seal encoder mask must be 48 × 48")
        image = np.asarray(mask, dtype=np.float32)[None]
        for kernel, mean, scale, bias in self.blocks:
            depth, height, width = image.shape
            padded = np.pad(image, ((0, 0), (1, 1), (1, 1)))
            windows = sliding_window_view(padded, (3, 3), axis=(1, 2))
            patches = np.ascontiguousarray(windows.transpose(1, 2, 0, 3, 4)).reshape(
                -1, depth * 9
            )
            activations = (patches @ kernel - mean) * scale + bias
            np.maximum(activations, 0, out=activations)
            pooled = activations.reshape(height // 2, 2, width // 2, 2, -1).max(
                axis=(1, 3)
            )
            image = pooled.transpose(2, 0, 1)
        spatial = image.reshape(80, 3, 2, 3, 2).mean(axis=(2, 4))
        result = self.output @ spatial.ravel() + self.bias
        return result / max(np.linalg.norm(result), np.float32(1e-12))


class NumpySealReader:
    @classmethod
    def load(cls, directory=MODEL_DIR):
        root = Path(directory)
        fit = (root / "fit.json").read_bytes()
        if sha256(fit).hexdigest() != FIT_SHA:
            raise ValueError("Different Shuowen seal fit receipt")
        for name, digest in json.loads(fit)["files"].items():
            if sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Different fitted asset {name}")
        encoder = Encoder(load_file(root / "encoder.safetensors"))
        with gzip.open(root / "dictionary.json.gz") as f:
            data = json.load(f)
        with np.load(root / "gallery.npz", allow_pickle=False) as arrays:
            return cls(encoder, data, arrays["optical"], arrays["learned"])

    def __init__(self, encoder, data, fixed, embeddings):
        self.encoder = encoder
        self.rows = data["rows"]
        self.entries = data["entries"]
        self.hashes = np.array([row["canonical_sha256"] for row in self.rows])
        if fixed.shape != (len(self.rows), 324) or embeddings.shape != (
            len(self.rows),
            96,
        ):
            raise ValueError("Different gallery geometry")
        self.fixed = fixed
        self.embeddings = embeddings

    def query_vectors(self, mask):
        return optical(mask), self.encoder(mask)

    def read(self, image):
        mask = canonical(image)
        if mask.any():
            eligible = np.flatnonzero(self.hashes != sha256(mask.tobytes()).hexdigest())
            if len(eligible):
                fixed, embedding = self.query_vectors(mask)
                structural = np.einsum(
                    "ij,j->i", self.fixed, fixed, dtype=np.float64, optimize=False
                )
                learned = np.einsum(
                    "ij,j->i",
                    self.embeddings,
                    embedding,
                    dtype=np.float64,
                    optimize=False,
                )
                scores = 0.5 * (structural + learned)
                row = self.rows[int(eligible[np.argmax(scores[eligible])])]
                head = row["head"]
                entry = self.entries[head]
                return dict(
                    head=head,
                    gloss=entry["gloss"],
                    xu_id=entry["id"],
                    text=entry["text"],
                    ref=row["ref"],
                    visual_head=head,
                )
        return dict.fromkeys(FIELDS)
