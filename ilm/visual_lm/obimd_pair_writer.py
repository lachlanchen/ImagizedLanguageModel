"""Restore two neighboring signs from an OBIMD hand-copy strip."""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

FLANK = 16
WIDTH = 2 * FLANK + 2
MISSING, PAD, HOLE = -1, -2, -3
MODES = ("learned", "optical_count", "position_frequency")


def decode_strip(raw, mask):
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode != "L" or im.height != 64 or im.width % 64:
            raise ValueError("Expected an L-mode horizontal strip of 64-pixel cells")
        cells = np.asarray(im).reshape(64, -1, 64).transpose(1, 0, 2)
    holes, bits = [], []
    for i, cell in enumerate(cells):
        if np.all(cell == cell[0, 0]) and cell[0, 0] == 127:
            holes.append(i)
            bits.append(None)
        else:
            if np.any((cell != 0) & (cell != 255)):
                raise ValueError("Visible cells must contain binary hand-copy pixels")
            bits.append(np.packbits(cell == 0).tobytes() if (cell == 0).any() else None)
    if holes != [mask, mask + 1]:
        raise ValueError("Mask start differs from the two pictured holes")
    return bits


def mosaic(pair):
    arrays = [
        np.unpackbits(np.frombuffer(v, dtype=np.uint8)).reshape(64, 64) for v in pair
    ]
    out = io.BytesIO()
    Image.fromarray(255 * (1 - np.concatenate(arrays, axis=1))).save(out, format="PNG")
    return out.getvalue()


def position_bin(start, n):
    return min(7, 8 * start // max(1, n - 1))


def window(indices, start):
    if not 0 <= start < len(indices) - 1:
        raise ValueError("Gap is outside the source")
    left, right = (
        indices[max(0, start - FLANK) : start],
        indices[start + 2 : start + 2 + FLANK],
    )
    return (
        [PAD] * (FLANK - len(left))
        + list(left)
        + [HOLE, HOLE]
        + list(right)
        + [PAD] * (FLANK - len(right))
    )


class SignModel(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.eye = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(1, 24, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(24, 48, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(48, 96, 3, 2, 1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(384, 96),
        )
        self.visual = nn.Linear(96, classes)
        self.slots = nn.Embedding(3, 96)
        self.pos = nn.Embedding(WIDTH, 96)
        self.bins = nn.Embedding(8, 96)
        layer = nn.TransformerEncoderLayer(
            96, 4, 256, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, 2, nn.LayerNorm(96), enable_nested_tensor=False
        )
        self.first, self.second = nn.Linear(96, classes), nn.Linear(96, classes)
        self.a, self.b = nn.Embedding(classes, 16), nn.Embedding(classes, 16)
        nn.init.normal_(self.a.weight, std=0.05)
        nn.init.normal_(self.b.weight, std=0.05)

    def read(self, packed):
        shifts = torch.arange(7, -1, -1, device=packed.device)
        pixels = ((packed[..., None] >> shifts) & 1).reshape(-1, 1, 64, 64).float()
        return self.eye(pixels)

    def forward(self, table, indices, bins):
        visible = indices >= 0
        feat = self.read(table[indices[visible]])
        slots = torch.zeros_like(indices)
        slots[:, FLANK] = 1
        slots[:, FLANK + 1] = 2
        x = self.slots(slots)
        x[visible] = feat
        x = x + self.pos.weight + self.bins(bins)[:, None]
        h = self.encoder(x, src_key_padding_mask=(indices == PAD))
        return self.first(h[:, FLANK]), self.second(h[:, FLANK + 1]), self.visual(feat)

    def losses(self, table, indices, bins, targets, visible_targets):
        u, v, optical = self(table, indices, bins)
        conditional = v + self.a(targets[:, 0]) @ self.b.weight.T
        pair = F.cross_entropy(u, targets[:, 0]) + F.cross_entropy(
            conditional, targets[:, 1]
        )
        visible = visible_targets[indices >= 0]
        annotated = visible >= 0
        read = (
            F.cross_entropy(optical[annotated], visible[annotated])
            if annotated.any()
            else optical.sum() * 0
        )
        return pair, read


class Counts:
    def __init__(self, classes):
        self.classes = classes
        self.unigram = np.zeros(classes, dtype=np.int64)
        self.histories = [defaultdict(Counter), defaultdict(Counter)]
        self.pairs = [Counter() for _ in range(9)]

    def observe(self, ids):
        for value in ids:
            if value >= 0:
                self.unigram[value] += 1
        for i, (a, b) in enumerate(zip(ids, ids[1:])):
            if min(a, b) >= 0:
                self.pairs[-1][a, b] += 1
                self.pairs[position_bin(i, len(ids))][a, b] += 1
        for direction, sequence in enumerate((ids, reversed(ids))):
            history = ()
            for j in sequence:
                if j < 0:
                    history = ()
                    continue
                for length in range(1, len(history) + 1):
                    self.histories[direction][history[-length:]][j] += 1
                history = (history + (j,))[-3:]

    def save(self, path):
        value = dict(
            unigram=self.unigram.tolist(),
            histories=[
                [[list(h), sorted(v.items())] for h, v in sorted(t.items())]
                for t in self.histories
            ],
            pairs=[[[a, b, n] for (a, b), n in sorted(t.items())] for t in self.pairs],
        )
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(value, f, separators=(",", ":"))

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        obj = cls(len(d["unigram"]))
        obj.unigram[:] = d["unigram"]
        obj.histories = [
            {tuple(h): dict(v) for h, v in items} for items in d["histories"]
        ]
        obj.pairs = [{(a, b): n for a, b, n in items} for items in d["pairs"]]
        return obj

    def backoff(self, hist, direction):
        probs = (self.unigram + 0.5) / (self.unigram.sum() + self.classes * 0.5)
        for order in range(1, min(len(hist), 3) + 1):
            row = self.histories[direction].get(hist[-order:])
            if row:
                probs *= 4
                for j, n in row.items():
                    probs[j] += n
                probs /= 4 + sum(row.values())
        return probs

    def joint_chunks(self, mode, visible, start):
        n = self.classes
        if mode == "position_frequency":
            base = self.backoff((), 0)
            global_pairs = self.pairs[-1]
            local = self.pairs[position_bin(start, len(visible))]
            # Preindex rows once to avoid scanning all observed pairs for each chunk.
            lists = []
            for counts in (global_pairs, local):
                by_first = defaultdict(list)
                for (a, b), cnt in counts.items():
                    by_first[a].append((b, cnt))
                lists.append(by_first)
            gden = sum(global_pairs.values()) + 4
            lden = sum(local.values()) + 4
            for lo in range(0, n, 64):
                probs = 4 * base[lo : lo + 64, None] * base[None, :]
                for offset, row in enumerate(probs):
                    for b, cnt in lists[0][lo + offset]:
                        row[b] += cnt
                    row *= 4 / gden
                    for b, cnt in lists[1][lo + offset]:
                        row[b] += cnt
                yield lo, probs / lden
            return

        def recent(seq):
            h = ()
            for i in seq:
                h = () if i is None else (h + (i,))[-3:]
            return h

        left = recent(visible[:start])
        right = recent(reversed(visible[start + 2 :]))
        pl = self.backoff(left, 0)
        pr = self.backoff(right, 1)
        # The reverse conditional has one row per possible b. Store its compact
        # backoff corrections, so evaluating all pairs needs O(64*K) workspace.
        rev = []
        base = self.backoff((), 1)
        for b in range(n):
            h = (right + (b,))[-3:]
            weight = 1.0
            correction = {}
            for order in range(1, len(h) + 1):
                counts = self.histories[1].get(h[-order:])
                if counts:
                    denom = sum(counts.values()) + 4
                    factor = 4 / denom
                    weight *= factor
                    correction = {k: v * factor for k, v in correction.items()}
                    for k, c in counts.items():
                        correction[k] = correction.get(k, 0.0) + c / denom
            rev.append((weight, correction))
        weights = np.array([w for w, _ in rev])
        corrections = defaultdict(list)
        for b, (_, sparse) in enumerate(rev):
            for a, delta in sparse.items():
                corrections[a].append((b, delta))
        for lo in range(0, n, 64):
            inv = base[lo : lo + 64, None] * weights[None, :]
            for i, row in enumerate(inv):
                a = lo + i
                for b, delta in corrections[a]:
                    row[b] += delta
                row *= pr * pl[a] * self.backoff((left + (a,))[-3:], 0)
            yield lo, inv


def learned_blocks(u, v, a, b, chunk_size=64):
    """Enumerate normalized joint rows from first/second logits and sign tables."""
    first = u.double().softmax(0)
    for lo in range(0, len(first), chunk_size):
        ab = a[lo : lo + chunk_size].double() @ b.double().T
        conditional = (v.double() + ab).softmax(1)
        yield (
            lo,
            (first[lo : lo + chunk_size, None] * conditional).detach().cpu().numpy(),
        )


def summarize(chunks, labels):
    n = len(labels)
    first, second = np.zeros(n), np.zeros(n)
    winners = []
    cursor = 0
    for lo, block in chunks:
        if (
            lo != cursor
            or block.ndim != 2
            or block.shape[1] != n
            or not np.isfinite(block).all()
            or np.any(block < 0)
        ):
            raise ValueError("Invalid pair probability block")
        cursor += len(block)
        first[lo:cursor] = block.sum(axis=1)
        second += block.sum(axis=0)
        flat = block.ravel()
        k = min(5, flat.size)
        threshold = np.partition(flat, flat.size - k)[-k]
        ids = np.concatenate(
            [np.flatnonzero(flat > threshold), np.flatnonzero(flat == threshold)[:k]]
        )
        ranked = sorted(
            ((float(flat[j]), lo + int(j) // n, int(j) % n) for j in ids),
            key=lambda x: (-x[0], x[1], x[2]),
        )[:k]
        winners.extend(ranked)
    total = first.sum()
    if cursor != n or total <= 0:
        raise ValueError("Incomplete pair probability law")
    winners = sorted(winners, key=lambda x: (-x[0], x[1], x[2]))[:5]
    pairs = [
        dict(labels=[labels[a], labels[b]], logp=float(np.log(p / total)))
        for p, a, b in winners
    ]
    top = [np.argsort(-row, kind="stable")[:5] for row in (first, second)]
    return dict(
        labels=pairs[0]["labels"],
        top_pairs=pairs,
        topk=[[labels[j] for j in js] for js in top],
        topk_logp=[
            np.log(row[js] / total).tolist() for row, js in zip((first, second), top)
        ],
    )


class PairWriter:
    def __init__(self, model, labels, exemplars, counts):
        self.model = model.eval()
        self.labels = labels
        self.label_exemplars = exemplars
        self.counts = counts

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        labels = json.loads((directory / "labels.json").read_bytes())
        with gzip.open(directory / "exemplars.bin.gz", "rb") as f:
            tiles = f.read()
        if (
            not labels
            or labels != sorted(set(labels), key=lambda k: k.encode())
            or len(tiles) != 512 * len(labels)
        ):
            raise ValueError("Invalid exemplar inventory")
        exemplars = {k: tiles[512 * i : 512 * (i + 1)] for i, k in enumerate(labels)}
        counts = Counts.load(directory / "counts.json.gz")
        if counts.classes != len(labels):
            raise ValueError("Inconsistent count alphabet")
        net = SignModel(len(labels))
        net.load_state_dict(load_file(str(directory / "writer.safetensors")))
        return cls(net, labels, exemplars, counts)

    @staticmethod
    def pack(bits):
        visible = [b for b in bits if b is not None]
        table = np.frombuffer(b"".join(visible), dtype=np.uint8).reshape(-1, 512).copy()
        idx = iter(range(len(visible)))
        return torch.from_numpy(table), [
            next(idx) if b is not None else MISSING for b in bits
        ]

    @torch.inference_mode()
    def visible_ids(self, table, idx):
        chunks = [
            self.model.visual(self.model.read(x)).argmax(1).tolist()
            for x in table.split(128)
            if len(x)
        ]
        labels = [j for chunk in chunks for j in chunk]
        return [labels[i] if i >= 0 else None for i in idx]

    def read_visible(self, source_png, mask):
        table, idx = self.pack(decode_strip(source_png, mask))
        return [
            self.labels[j] if j is not None else None
            for j in self.visible_ids(table, idx)
        ]

    @torch.inference_mode()
    def predict(self, source_png, mask, mode="learned"):
        if mode not in MODES:
            raise ValueError("Unknown restoration mode")
        bits = decode_strip(source_png, mask)
        table, idx = self.pack(bits)
        if mode == "learned":
            u, v, _ = self.model(
                table,
                torch.tensor([window(idx, mask)]),
                torch.tensor([position_bin(mask, len(bits))]),
            )
            chunks = learned_blocks(
                u[0], v[0], self.model.a.weight, self.model.b.weight
            )
        else:
            ids = self.visible_ids(table, idx) if mode == "optical_count" else idx
            chunks = self.counts.joint_chunks(mode, ids, mask)
        result = summarize(chunks, self.labels)
        return dict(
            **result,
            png=mosaic([self.label_exemplars[k] for k in result["labels"]]),
            mask=mask,
            mode=mode,
        )
