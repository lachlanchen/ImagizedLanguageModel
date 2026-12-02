"""Predict the next physical print cell from suffix counts and a finite field of ink."""

from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter
from torch import nn

from ilm.visual_lm.portable_writer import DEFAULT_FONT, read_text

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/optical_field"
SCALES = (2, 8, 32, 64)
ORDER = 5
RADIX = 128


class Alphabet:
    """Class zero is a paragraph end. Other classes are sorted by their physical bitmap."""

    def __init__(self, cells):
        self.cells = np.ascontiguousarray(cells, dtype=np.uint8)
        self.by_ink = {bytes(row): i for i, row in enumerate(self.cells) if i}
        if len(self.by_ink) != len(cells) - 1 or len(cells) >= RADIX:
            raise ValueError("Invalid print inventory")
        ink = (
            np.unpackbits(self.cells, axis=1)
            .reshape(-1, 4, 8, 4, 8)
            .mean((2, 4))
            .reshape(len(cells), 16)
        )
        self.features = np.column_stack(
            (ink, np.arange(len(cells)) == 0, np.ones(len(cells)))
        ).astype(np.float32)
        self.features[0, :16] = 0

    @classmethod
    def supplied(cls):
        chars = "".join(chr(i) for i in range(32, 127))
        shapes = np.unique(read_text(chars, DEFAULT_FONT), axis=0)
        return cls(np.vstack((np.zeros((1, 128), np.uint8), shapes)))

    def read(self, cells):
        try:
            return np.fromiter(
                (self.by_ink[bytes(c)] for c in cells), np.int64, count=len(cells)
            )
        except KeyError as err:
            raise ValueError(
                "Input contains a cell outside the supplied print inventory"
            ) from err

    def text_table(self):
        chars = "".join(chr(i) for i in range(32, 127))
        return {
            **dict(zip(chars, self.read(read_text(chars, DEFAULT_FONT)), strict=True)),
            "\n": 0,
        }


def text_ids(text, table):
    return np.fromiter((table[c] for c in text), np.int64, count=len(text))


def histories(seq):
    """Five previous cells in reading order for each eligible next-cell decision."""
    return np.lib.stride_tricks.sliding_window_view(seq, ORDER)[:-1]


class LocalLaw:
    def __init__(self, keys, logp):
        self.keys = keys
        self.logp = logp

    def lookup(self, last):
        result = np.zeros(len(last), np.int32)
        key = np.zeros(len(last), np.int64)
        for depth in range(ORDER):
            key += (last[:, -1 - depth] + 1) * RADIX**depth
            j = np.searchsorted(self.keys, key).clip(max=len(self.keys) - 1)
            result = np.where(self.keys[j] == key, j, result)
        return result.astype(np.int32)

    @classmethod
    def fit(cls, books, size, dest):
        x = np.concatenate([histories(b) for b in books]).astype(np.int64)
        y = np.concatenate([b[ORDER:] for b in books])
        key = np.zeros(len(y), np.int64)
        out = {"unigram": np.bincount(y, minlength=size)}
        for depth in range(1, ORDER + 1):
            key += (x[:, -depth] + 1) * RADIX ** (depth - 1)
            ids, ix, support = np.unique(key, return_inverse=True, return_counts=True)
            keep = support >= 3
            table = np.bincount(ix * size + y, minlength=len(ids) * size).reshape(
                -1, size
            )[keep]
            r, c = np.nonzero(table)
            out[f"k{depth}"] = ids[keep]
            out[f"r{depth}"] = r.astype(np.int32)
            out[f"c{depth}"] = c.astype(np.uint8)
            out[f"n{depth}"] = table[r, c].astype(np.int32)
        np.savez_compressed(dest, **out)
        return cls.load(dest)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as store:
            unigram = store["unigram"].astype(np.float64) + 0.5
            p = (unigram / unigram.sum())[None, :].astype(np.float32)
            probs = [p]
            keys = [np.zeros(1, np.int64)]
            for depth in range(1, ORDER + 1):
                ids = store[f"k{depth}"]
                counts = np.zeros((len(ids), p.shape[1]), np.float32)
                counts[store[f"r{depth}"], store[f"c{depth}"]] = store[f"n{depth}"]
                parent = ids % RADIX ** (depth - 1)
                j = np.searchsorted(keys[-1], parent)
                if not np.array_equal(keys[-1][j], parent):
                    raise ValueError("Missing suffix parent")
                strength = np.count_nonzero(counts, axis=1)[:, None]
                p = (
                    (counts + strength * p[j])
                    / (counts.sum(1, keepdims=True) + strength)
                ).astype(np.float32)
                keys.append(ids)
                probs.append(p)
        allkeys = np.concatenate(keys)
        assert (np.diff(allkeys) > 0).all()
        return cls(allkeys, np.log(np.concatenate(probs)))


def field_features(sequence, alphabet, horizon):
    """Feature at t includes cell t. One row predicts t+1. Left padding has zero features."""
    rows = alphabet.features[sequence]
    n, d = rows.shape
    padded = np.pad(rows, ((ORDER - 1, 0), (0, 0)))
    components = [padded[j : j + n] for j in range(ORDER)]
    for scale in SCALES:
        decay = np.exp(-1 / scale)
        state = lfilter([1 - decay], [1, -decay], rows, axis=0)
        trimmed = state.copy()
        trimmed[horizon:] -= decay**horizon * state[:-horizon]
        components.append((trimmed / (1 - decay**horizon)).astype(np.float32))
    return np.concatenate(components, axis=1)


def last_features(prefixes, alphabet, horizon):
    """Independent finite sum for batched inference, including short, left-padded prompts."""
    ids = prefixes[:, -horizon:]
    valid = ids >= 0
    rows = alphabet.features[np.maximum(ids, 0)] * valid[:, :, None]
    cols = [rows[:, -ORDER:].reshape(len(rows), -1)]
    ages = np.arange(rows.shape[1] - 1, -1, -1)
    for scale in SCALES:
        decay = np.exp(-1 / scale)
        weights = decay**ages * ((1 - decay) / (1 - decay**horizon))
        cols.append(np.einsum("t,btd->bd", weights, rows, optimize=False))
    return np.concatenate(cols, axis=1).astype(np.float32)


class Residual(nn.Module):
    def __init__(self, alphabet):
        super().__init__()
        d = alphabet.features.shape[1] * (ORDER + len(SCALES))
        self.map = nn.Sequential(
            nn.Linear(d, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, len(alphabet.cells)),
        )
        nn.init.zeros_(self.map[-1].weight)
        nn.init.zeros_(self.map[-1].bias)

    def forward(self, optical, log_prior):
        return self.map(optical) + log_prior


class FieldWriter:
    def __init__(self, arm="long", device="cpu", folder=MODEL):
        from safetensors.torch import load_file

        if arm not in ("long", "short", "counts", "all_counts"):
            raise ValueError("Unknown model arm")
        self.alphabet = Alphabet(np.load(folder / "ink.npy", allow_pickle=False))
        self.law = LocalLaw.load(
            folder / ("all_counts.npz" if arm == "all_counts" else "counts.npz")
        )
        self.device = torch.device(device)
        self.horizon = 256 if arm == "long" else 5
        self.net = None
        if arm in ("short", "long"):
            self.net = Residual(self.alphabet).to(device)
            self.net.load_state_dict(load_file(str(folder / (arm + ".safetensors"))))
            self.net.eval()

    @torch.inference_mode()
    def logits(self, prefixes):
        prior = self.law.logp[self.law.lookup(prefixes[:, -ORDER:])]
        if self.net is None:
            return prior
        x = last_features(prefixes, self.alphabet, self.horizon)
        return (
            self.net(
                torch.from_numpy(x).to(self.device),
                torch.from_numpy(prior).to(self.device),
            )
            .cpu()
            .numpy()
        )

    def generate(self, prefixes, limit, temperature=0.0, seed=0, row_ids=None):
        if limit < 1:
            raise ValueError("Expected a positive output limit")
        if temperature < 0 or not np.isfinite(temperature):
            raise ValueError("Temperature must be finite and nonnegative")
        rng = []
        if temperature:
            if row_ids is None:
                row_ids = range(len(prefixes))
            rng = [
                np.random.default_rng(np.random.SeedSequence([seed, int(i)]))
                for i in row_ids
            ]
            if len(rng) != len(prefixes):
                raise ValueError("Each prompt needs one sample identity")
        history = np.full((len(prefixes), 256), -1, np.int64)
        for i, prefix in enumerate(prefixes):
            if len(prefix):
                tail = prefix[-256:]
                history[i, -len(tail) :] = tail
        out = np.zeros((len(history), limit), np.uint8)
        alive = np.arange(len(history))
        lengths = np.full(len(history), limit, np.int32)
        for j in range(limit):
            scores = self.logits(history[alive])
            if temperature:
                proba = np.exp(
                    (scores.astype(np.float64) - scores.max(1, keepdims=True))
                    / temperature
                )
                cum = proba.cumsum(1)
                draws = np.array([rng[i].random() for i in alive]) * cum[:, -1]
                y = (cum <= draws[:, None]).sum(1).clip(max=scores.shape[1] - 1)
            else:
                y = scores.argmax(1)
            out[alive, j] = y
            lengths[alive[y == 0]] = j
            alive = alive[y != 0]
            if not len(alive):
                break
            history[alive, :-1] = history[alive, 1:]
            history[alive, -1] = y[y != 0]
        return out, lengths
