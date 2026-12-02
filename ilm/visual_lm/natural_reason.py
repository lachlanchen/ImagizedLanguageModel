"""Read a pictured dictionary entry and compose an answer from image runs."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

CELL = 32
FEATURES = 200


def read_runs(image):
    """Split aligned ink into runs, joining wrapped lines in reading order."""
    pixels = 255 - np.asarray(image.convert("L"))
    h, w = pixels.shape
    if not h or not w or h % CELL or w % CELL:
        raise ValueError("Input height and width must be multiples of 32 pixels")
    rows = []
    for y in range(0, h, CELL):
        cells = pixels[y : y + CELL].reshape(CELL, -1, CELL).transpose(1, 0, 2)
        occupied = cells.any(axis=(1, 2))
        edges = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
        rows.append([cells[lo:hi].tobytes() for lo, hi in edges.reshape(-1, 2)])
    return rows


def picture(runs, columns=80):
    """Lay out whole runs of original ink in rows with one blank cell between words."""
    lines, row, occupied = [], [], 0
    for run in runs:
        length = len(run) // CELL**2
        if row and occupied + 1 + length > columns:
            lines.append(row)
            row, occupied = [], 0
        occupied += length + bool(row)
        row.append(run)
    lines.append(row)
    return row_picture(lines)


def row_picture(lines):
    width = max(
        1,
        max(
            (sum(len(w) // CELL**2 for w in r) + max(len(r) - 1, 0) for r in lines),
            default=1,
        ),
    )
    img = np.zeros((max(1, len(lines)) * CELL, width * CELL), np.uint8)
    for i, row in enumerate(lines):
        x = 0
        for word in row:
            cells = np.frombuffer(word, np.uint8).reshape(-1, CELL, CELL)
            strip = cells.transpose(1, 0, 2).reshape(CELL, -1)
            img[i * CELL : (i + 1) * CELL, x : x + strip.shape[1]] = strip
            x += strip.shape[1] + CELL
    return Image.fromarray(255 - img)


@lru_cache(maxsize=4096)
def cell_key(cell):
    return sha256(cell).digest()[:8]


@lru_cache(maxsize=16384)
def shape(run):
    feats = np.zeros(FEATURES, np.float32)
    if not run:
        return feats
    pixels = np.frombuffer(run, np.uint8).reshape(-1, CELL, CELL)
    keys = [cell_key(p.tobytes()) for p in pixels]
    for n in (1, 2, 3):
        for i in range(len(keys) - n + 1):
            val = int.from_bytes(
                sha256(b"".join(keys[i : i + n])).digest()[:4], "little"
            )
            feats[val % 128] += 1 if val & 128 else -1
    feats[:128] /= max(1, np.linalg.norm(feats[:128]))
    feats[128:192] = pixels.reshape(-1, 8, 4, 8, 4).mean(axis=(0, 2, 4)).ravel() / 255
    feats[192:] = [
        min(len(keys) / 15, 2),
        *[int.from_bytes(k[:2], "little") / 65535 for k in (keys[0], keys[-1])],
        *[len(keys) == j for j in range(1, 6)],
    ]
    return feats


class ReasonWriter(nn.Module):
    def __init__(self, bank_size, hidden=64):
        super().__init__()
        self.eye = nn.Linear(FEATURES, hidden)
        self.region = nn.Embedding(4, hidden)
        self.local = nn.Conv1d(hidden, hidden, 5, padding=2)
        self.key = nn.Linear(hidden, hidden)
        self.locate = nn.Linear(hidden, 1)
        self.initial = nn.Linear(hidden, hidden)
        self.decoder = nn.GRU(hidden, hidden, batch_first=True)
        self.words = nn.Linear(2 * hidden, bank_size)
        self.copy = nn.Linear(2 * hidden, 1)
        self.continue_copy = nn.Parameter(torch.tensor(1.0))
        self.start = nn.Parameter(torch.zeros(hidden))

    def encode(self, source, regions):
        mask = regions.ne(0)
        x = torch.tanh(self.eye(source) + self.region(regions)) * mask.unsqueeze(-1)
        enc = torch.tanh(x + self.local(x.transpose(1, 2)).transpose(1, 2))
        state = self.initial(
            (enc * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        )
        return enc, self.key(enc), self.locate(enc).transpose(1, 2), mask, state[None]

    def scores(self, encoded, previous, previous_ids, source_ids, hidden=None):
        enc, keys, prior, mask, initial = encoded
        x = torch.tanh(self.eye(previous))
        x = torch.where(previous_ids.eq(-1).unsqueeze(-1), self.start, x)
        dec, state = self.decoder(x, initial if hidden is None else hidden)
        prev_match = previous_ids.unsqueeze(-1).eq(source_ids[:, None])
        continuation = F.pad(prev_match[:, :, :-1], (1, 0))
        scores = dec @ keys.transpose(1, 2) / (keys.shape[-1] ** 0.5)
        scores = scores + prior + self.continue_copy * continuation
        log_ptr = scores.masked_fill(~mask[:, None], -torch.inf).log_softmax(-1)
        features = torch.cat((dec, log_ptr.exp() @ enc), -1)
        gate = self.copy(features)
        return (
            self.words(features).log_softmax(-1) + F.logsigmoid(-gate),
            log_ptr + F.logsigmoid(gate),
            state,
        )


def crop_word(run):
    return run[: -(CELL**2)]


@lru_cache(maxsize=4096)
def last_ink(run):
    if not run:
        return np.zeros(64, np.float32)
    pix = np.frombuffer(run[-(CELL**2) :], np.uint8).reshape(8, 4, 8, 4)
    return pix.mean((1, 3)).reshape(64).astype(np.float32) / 255


class CroppingWriter(ReasonWriter):
    def __init__(self, bank_size):
        super().__init__(bank_size)
        self.trim = nn.Linear(64, 1)
        nn.init.zeros_(self.trim.weight)
        nn.init.constant_(self.trim.bias, -1.0)

    def split_copy(self, log_ptr, endings, valid):
        logits = self.trim(endings).transpose(1, 2)
        keep = F.logsigmoid(-logits).masked_fill(~valid[:, None], 0.0)
        cut = F.logsigmoid(logits).masked_fill(~valid[:, None], -torch.inf)
        return log_ptr + keep, log_ptr + cut


class VisualAnswerer:
    def __init__(self, net, atlas):
        self.net = net.eval()
        self.atlas = atlas
        self.ids = {w: i for i, w in enumerate(atlas)}

    @classmethod
    def load(cls, folder, arm, *, atlas_path=None):
        from safetensors.torch import load_file
        import zipfile

        folder = Path(folder)
        with zipfile.ZipFile(atlas_path or folder / "atlas.zip") as z:
            atlas = [b""] + [z.read(n) for n in sorted(z.namelist())]
        weights = load_file(folder / (arm + ".safetensors"), device="cpu")
        model = (
            CroppingWriter(len(atlas))
            if "trim.weight" in weights
            else ReasonWriter(len(atlas))
        )
        model.load_state_dict(weights)
        return cls(model, atlas)

    @torch.inference_mode()
    def answer(self, page, question, limit=50):
        rows = read_runs(page)
        q = [w for row in read_runs(question) for w in row]
        body = [w for row in rows[1:] for w in row]
        if not rows[0] or not body or not q:
            raise ValueError(
                "The model requires a headword row, source paragraph and question"
            )
        src = rows[0] + body + q
        types = [1] * len(rows[0]) + [2] * len(body) + [3] * len(q)
        extra = {}
        crops = (
            [crop_word(w) for w in src] if isinstance(self.net, CroppingWriter) else []
        )
        for w in src + crops:
            if w not in self.ids and w not in extra:
                extra[w] = len(self.atlas) + len(extra)
        words = self.atlas + list(extra)
        keys = [self.ids[w] if w in self.ids else extra[w] for w in src]
        ids = torch.tensor([keys])
        if crops:
            cut_keys = torch.tensor(
                [[self.ids[w] if w in self.ids else extra[w] for w in crops]]
            )
            endings = torch.from_numpy(np.stack([last_ink(w) for w in src]))[None]
        x = torch.from_numpy(np.stack([shape(w) for w in src]))[None]
        enc = self.net.encode(x, torch.tensor([types]))
        out, hist, h = [], -1, None
        for _ in range(limit):
            prev = shape(words[hist]) if hist >= 0 else shape(b"")
            vocab, ptr, h = self.net.scores(
                enc, torch.from_numpy(prev)[None, None], torch.tensor([[hist]]), ids, h
            )
            probs = F.pad(vocab[0, 0].exp(), (0, len(extra)))
            if crops:
                ptr, trimmed = self.net.split_copy(ptr, endings, cut_keys.ne(0))
                probs.scatter_add_(0, cut_keys[0], trimmed[0, 0].exp())
            probs.scatter_add_(0, ids[0], ptr[0, 0].exp())
            hist = int(probs.argmax())
            if hist == 0:
                return out, True
            out.append(words[hist])
        return out, False
