"""Autoregressive prediction of a pictured English definition from a Chinese usage strip."""

from dataclasses import asdict, dataclass
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

PAD, DEFINE, TRANSLATE, SEP, BOS, END, UNKNOWN = range(7)
OFFSET = 7
ESCAPE = 1 / 1024
CAP = 192


def key(raw):
    return sha256(raw).hexdigest()


def read_image(image):
    if image.mode != "L" or image.height != 32 or image.width % 32:
        raise ValueError("Expected a single strip of 32-pixel grayscale cells")
    ink = (255 - np.asarray(image)).reshape(32, -1, 32).transpose(1, 0, 2)
    blobs = [tile.tobytes() for tile in ink]
    keys = tuple(map(key, blobs))
    return keys, dict(zip(keys, blobs))


def image_from_ink(blobs):
    if not blobs:
        return Image.new("L", (1, 32), 255)
    values = np.frombuffer(b"".join(blobs), np.uint8).reshape(-1, 32, 32)
    return Image.fromarray(255 - values.transpose(1, 0, 2).reshape(32, -1))


class Inventory:
    def __init__(self, blobs, output):
        self.blobs = list(blobs)
        self.ids = {key(raw): OFFSET + i for i, raw in enumerate(blobs)}
        self.num_train = len(self.ids) + OFFSET
        self.output = list(output)
        if len(self.ids) != len(blobs) or len(set(self.output)) != len(self.output):
            raise ValueError("Duplicate ink")
        if not all(OFFSET <= i < self.num_train for i in self.output):
            raise ValueError("Output outside trained ink")
        self.labels = [END] + self.output

    @classmethod
    def from_training(cls, rows, palette):
        source = set()
        output = set()
        for row in rows:
            source.update(row["head"])
            source.update(row["example"])
            output.update(row["gloss"])
            output.update(row.get("translation") or ())
        keys = sorted(source | output)
        index = {k: i + OFFSET for i, k in enumerate(keys)}
        blobs = [palette[k] for k in keys]
        if any(len(b) != 1024 or key(b) != k for k, b in zip(keys, blobs)):
            raise ValueError("Training tile digest mismatch")
        return cls(blobs, [index[k] for k in sorted(output)])

    def ids_of(self, keys):
        return tuple(self.ids[k] for k in keys)

    def add(self, keys, palette):
        for k in sorted(set(keys) - self.ids.keys()):
            b = palette[k]
            if len(b) != 1024 or key(b) != k:
                raise ValueError("Input tile digest mismatch")
            self.ids[k] = len(self.blobs) + OFFSET
            self.blobs.append(b)

    def optics(self):
        im = np.frombuffer(b"".join(self.blobs), np.uint8).reshape(-1, 16, 2, 16, 2)
        pooled = im.mean(axis=(2, 4), dtype=np.float32).reshape(-1, 256) / 255
        return torch.from_numpy(np.pad(pooled, ((OFFSET, 0), (0, 0))))

    def save(self, directory):
        with gzip.GzipFile(str(directory / "ink.bin.gz"), "wb", mtime=0) as f:
            f.write(b"".join(self.blobs[: self.num_train - OFFSET]))
        (directory / "output.json").write_text(json.dumps(self.output) + "\n")

    @classmethod
    def load(cls, directory):
        with gzip.open(directory / "ink.bin.gz", "rb") as f:
            blobs = list(iter(lambda: f.read(1024), b""))
        if any(len(b) != 1024 for b in blobs):
            raise ValueError("Incomplete training ink bank")
        return cls(blobs, json.loads((directory / "output.json").read_bytes()))


@dataclass(frozen=True)
class Config:
    width: int = 192
    heads: int = 4
    layers: int = 3
    ff: int = 512
    dropout: float = 0.1
    max_len: int = 768


def pad(rows, device):
    batch = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
    for i, row in enumerate(rows):
        batch[i, : len(row)] = row
    return torch.from_numpy(batch).to(device)


class Writer(nn.Module):
    def __init__(self, inventory, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.known = inventory.num_train
        self.emb = nn.Embedding(self.known, cfg.width, padding_idx=PAD)
        self.eye = nn.Linear(256, cfg.width, bias=False)
        self.pos = nn.Embedding(cfg.max_len, cfg.width)
        enc = nn.TransformerEncoderLayer(
            cfg.width,
            cfg.heads,
            cfg.ff,
            cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        dec = nn.TransformerDecoderLayer(
            cfg.width,
            cfg.heads,
            cfg.ff,
            cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.reader = nn.TransformerEncoder(
            enc, cfg.layers, norm=nn.LayerNorm(cfg.width), enable_nested_tensor=False
        )
        self.writer = nn.TransformerDecoder(
            dec, cfg.layers, norm=nn.LayerNorm(cfg.width)
        )
        self.out = nn.Linear(cfg.width, len(inventory.labels))
        self.register_buffer("ink", inventory.optics(), persistent=False)
        self.register_buffer(
            "surfaces", torch.tensor(inventory.labels), persistent=False
        )
        self.register_buffer(
            "causal",
            torch.ones((cfg.max_len, cfg.max_len), dtype=torch.bool).triu(1),
            persistent=False,
        )
        self.register_buffer(
            "address", torch.empty(0, dtype=torch.long), persistent=False
        )
        self.update_ink(inventory)
        # PyTorch's transformer replicas start identical without an explicit initialization.
        for name, param in self.named_parameters():
            if param.ndim > 1:
                if name in ("emb.weight", "pos.weight"):
                    nn.init.normal_(param, std=0.12)
                else:
                    nn.init.xavier_uniform_(param)

    def update_ink(self, inventory):
        self.ink = inventory.optics().to(self.emb.weight.device)
        self.address = torch.full(
            (len(self.ink),), -1, dtype=torch.long, device=self.ink.device
        )
        self.address[self.surfaces] = torch.arange(
            len(self.surfaces), device=self.ink.device
        )

    def embed(self, ids):
        if ids.size(1) > self.cfg.max_len:
            raise ValueError("Pictured sequence exceeds the registered position limit")
        addr = torch.where(ids < self.known, ids, UNKNOWN)
        positions = torch.arange(ids.size(1), device=ids.device)
        return self.emb(addr) + self.eye(self.ink[ids]) + self.pos(positions)[None]

    def encode(self, src):
        mask = src == PAD
        return self.reader(self.embed(src), src_key_padding_mask=mask), mask

    def decode(self, mem, mask, prev):
        n = prev.size(1)
        h = self.writer(
            self.embed(prev),
            mem,
            tgt_mask=self.causal[:n, :n],
            tgt_is_causal=True,
            memory_key_padding_mask=mask,
        )
        return self.out(h)

    def costs(self, src, target):
        mem, mask = self.encode(src)
        return self.costs_with_memory(mem, mask, target)

    def costs_with_memory(self, mem, mask, target):
        prev = F.pad(target[:, :-1], (1, 0), value=BOS)
        logits = self.decode(mem, mask, prev).float()
        labels = self.address[target]
        known = -F.log_softmax(logits, dim=-1).gather(
            -1, labels.clamp_min(0).unsqueeze(-1)
        ).squeeze(-1) - math.log1p(-ESCAPE)
        # Each unseen raster has the same mass. The excluded fraction among
        # 256**1024 possible tiles is smaller than double precision can represent.
        unseen = 1024 * math.log(256) - math.log(ESCAPE)
        costs = torch.where(labels >= 0, known, unseen).masked_fill(target == PAD, 0)
        return costs.sum(1), (target != PAD).sum(1)

    @torch.inference_mode()
    def free(self, src, cap=CAP):
        mem, mask = self.encode(src)
        prev = torch.full((len(src), 1), BOS, device=src.device)
        ended = torch.zeros(len(src), dtype=torch.bool, device=src.device)
        outputs = []
        for _ in range(cap):
            nxt = self.surfaces[self.decode(mem, mask, prev)[:, -1].argmax(-1)]
            outputs.append(nxt)
            ended |= nxt == END
            if ended.all():
                break
            prev = torch.cat((prev, nxt[:, None]), dim=1)
        rows = torch.stack(outputs, dim=1).tolist()
        return [(r[: r.index(END)], "eos") if END in r else (r, "cap") for r in rows]

    def save(self, directory, inventory):
        directory = Path(directory)
        inventory.save(directory)
        (directory / "architecture.json").write_text(
            json.dumps(asdict(self.cfg), indent=2) + "\n"
        )
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
            str(directory / "writer.safetensors"),
        )

    @classmethod
    def load(cls, directory, device="cpu"):
        directory = Path(directory)
        inv = Inventory.load(directory)
        net = cls(
            inv, Config(**json.loads((directory / "architecture.json").read_bytes()))
        )
        net.load_state_dict(load_file(str(directory / "writer.safetensors")))
        return net.to(device).eval(), inv


def source(head, example, translate=False):
    return (TRANSLATE if translate else DEFINE, *head, SEP, *example)


@torch.inference_mode()
def evaluate_queries(net, queries, candidates):
    """Independent per-event conditional, head-only, and calibrated log scores plus free replies."""
    if len(queries) != len(candidates) or not all(candidates):
        raise ValueError("Each query needs its own candidate list")
    device = net.emb.weight.device
    both = [source(h, x) for h, x in queries] + [source(h, ()) for h, _ in queries]
    inputs = pad(both, device)
    mem, mask = net.encode(inputs)
    n = len(queries)
    def_scores = [[] for _ in range(n)]
    base_scores = [[] for _ in range(n)]
    for offset, scores in [(0, def_scores), (n, base_scores)]:
        ids = [i + offset for i, choices in enumerate(candidates) for _ in choices]
        ends = [(*c, END) for choices in candidates for c in choices]
        for start in range(0, len(ids), 32):
            pick = ids[start : start + 32]
            costs, num = net.costs_with_memory(
                mem[pick], mask[pick], pad(ends[start : start + 32], device)
            )
            for i, score in zip(pick, (-costs / num).tolist()):
                scores[i - offset].append(score)
    replies = net.free(inputs)
    return [
        dict(
            conditional=d,
            head_only=b,
            calibrated=[x - y for x, y in zip(d, b)],
            free=replies[i],
            blind_free=replies[i + n],
        )
        for i, (d, b) in enumerate(zip(def_scores, base_scores))
    ]
