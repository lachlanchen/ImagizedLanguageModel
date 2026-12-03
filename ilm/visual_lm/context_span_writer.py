"""An image-conditioned low-rank distribution over sentence edits and their rendered aliases."""

from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from ilm.visual_lm.natural_reason import FEATURES, shape
from ilm.visual_lm.span_edit_paths import SpanEditIndex

FIELDS = ("title", "section", "before", "sentence", "after")
PARENT = (
    Path(__file__).resolve().parents[2]
    / "models/discofuse_visual_twins/paired/model.safetensors"
)
PARENT_HASH = "cbd5980c18994723576ed1d5959407a04e652dd9ccc083ae40ae50d59e72de6a"
RANK = 2


@lru_cache(maxsize=4096)
def optical(run):
    return shape(run)


@dataclass
class Prepared:
    page: object
    paths: SpanEditIndex
    features: tuple
    removals: tuple
    insertions: tuple
    target_paths: dict = field(default_factory=dict)


def intervals(length, offset, empty):
    left, right = torch.triu_indices(length + 1, length + 1, offset=0 if empty else 1)
    return left + offset, right + offset


def length_bucket(width):
    # Exact word counts through eight, then an octave per bucket.
    return torch.where(
        width <= 8, width, 9 + (width.float() / 9).clamp_min(1).log2().long()
    ).clamp_max(19)


class SpanWriter(nn.Module):
    def __init__(self):
        super().__init__()
        # Included in the released state so inference can run independently.
        self.register_buffer("eye_weight", torch.zeros(64, FEATURES))
        self.register_buffer("eye_bias", torch.zeros(64))
        self.register_buffer("local_weight", torch.zeros(64, 64, 5))
        self.register_buffer("local_bias", torch.zeros(64))
        self.project = nn.Linear(64 + 5 + 6, 32)
        self.global_state = nn.Linear(32 * 4, 32)
        self.boundary = nn.Linear(32 * 3, 32)
        self.head = nn.Linear(32, 4 * RANK)
        self.remove_length = nn.Embedding(20, RANK)
        self.insert_length = nn.Embedding(20, RANK)
        self.empty_insert = nn.Linear(32, RANK)
        self.gate = nn.Linear(32, RANK + 1)
        nn.init.zeros_(self.remove_length.weight)
        nn.init.zeros_(self.insert_length.weight)

    @classmethod
    def from_parent(cls):
        if sha256(PARENT.read_bytes()).hexdigest() != PARENT_HASH:
            raise ValueError("Changed parent optical parameters")
        src = load_file(PARENT)
        net = cls()
        net.eye_weight.copy_(src["eye.weight"])
        net.eye_bias.copy_(src["eye.bias"] + src["region.weight"][2])
        net.local_weight.copy_(src["local.weight"])
        net.local_bias.copy_(src["local.bias"])
        return net

    @torch.no_grad()
    def prepare(self, page, palette):
        grid = SpanEditIndex(page)
        title = set(page.title)
        focus = set(page.sentence)
        features = []
        offset = 0
        copy_left, copy_right = [], []
        for i, name in enumerate(FIELDS):
            words = getattr(page, name)
            n = len(words)
            if n:
                raw = torch.from_numpy(
                    np.stack([optical(palette[key]) for key in words])
                )
                eye = F.linear(raw, self.eye_weight, self.eye_bias).tanh()
                local = F.conv1d(
                    eye.T[None], self.local_weight, self.local_bias, padding=2
                )
                encoded = (eye + local[0].T).tanh()
                aux = torch.zeros(n, 11)
                aux[:, i] = 1
                for pos, w in enumerate(words):
                    aux[pos, 5:] = torch.tensor(
                        (
                            pos / max(n - 1, 1),
                            pos == 0,
                            pos == n - 1,
                            w in title,
                            w in focus,
                            min(24, len(palette[w]) // 1024) / 24,
                        )
                    )
                features.append(torch.cat((encoded, aux), dim=1))
            else:
                features.append(torch.empty(0, self.project.in_features))
            a, b = intervals(n, offset, False)
            copy_left.append(a)
            copy_right.append(b)
            if name == "sentence":
                removals = intervals(n, offset, True)
            offset += n + 1
        ins = torch.cat(copy_left), torch.cat(copy_right)
        if removals[0].numel() != len(grid.removals) or ins[0].numel() + 1 != len(
            grid.insertions
        ):
            raise ValueError("Span feature and motor address counts differ")
        return Prepared(page, grid, tuple(features), removals, ins)

    def log_tables(self, example):
        fields = [self.project(v).tanh() for v in example.features]
        zero = self.head.weight.new_zeros(1, 32)

        def average(v):
            return v.mean(0) if len(v) else zero[0]

        focus = fields[3]
        query = self.global_state(
            torch.cat((average(fields[0]), average(focus), focus[0], focus[-1]))
        ).tanh()
        boundaries = []
        for v in fields:
            before = torch.cat((zero, v))
            after = torch.cat((v, zero))
            boundary_input = torch.cat(
                (before, after, query.expand(len(before), -1)), dim=1
            )
            boundaries.append(self.head(self.boundary(boundary_input).tanh()))
        scores = torch.cat(boundaries).view(-1, 4, RANK)
        a, b = example.removals
        remove = scores[a, 0] + scores[b, 1] + self.remove_length(length_bucket(b - a))
        a, b = example.insertions
        copy = scores[a, 2] + scores[b, 3] + self.insert_length(length_bucket(b - a))
        insert = torch.cat((self.empty_insert(query)[None], copy))
        return (
            self.gate(query).log_softmax(0),
            remove.T.log_softmax(1),
            insert.T.log_softmax(1),
        )

    @staticmethod
    def route_ids(example, target):
        pairs = list(example.paths.paths(target))
        if not pairs:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(pairs, dtype=torch.long).T

    @staticmethod
    def surface_score(tables, ids, identity):
        gate, remove, insert = tables
        parts = []
        if identity:
            parts.append(gate[:1])
        if ids.shape[1]:
            parts.append(
                (gate[1:, None] + remove[:, ids[0]] + insert[:, ids[1]]).reshape(-1)
            )
        if not parts:
            return None
        return torch.cat(parts).logsumexp(0)

    def loss(self, example, targets):
        unique = tuple(dict.fromkeys(tuple(t) for t in targets))
        scored = []
        tabs = self.log_tables(example)
        for target in unique:
            if target not in example.target_paths:
                example.target_paths[target] = self.route_ids(example, target)
            score = self.surface_score(
                tabs, example.target_paths[target], target == example.page.sentence
            )
            if score is not None:
                scored.append(score)
        return -torch.stack(scored).logsumexp(0) if scored else None

    @torch.inference_mode()
    def write(self, example):
        tables = self.log_tables(example)
        _, remove, insert = tables
        candidates = {example.page.sentence: None}
        for mode in range(RANK):
            removals = remove[mode].argsort(descending=True, stable=True)[:3].tolist()
            insertions = insert[mode].argsort(descending=True, stable=True)[:3].tolist()
            for r in removals:
                for s in insertions:
                    candidates[example.paths.paint(r, s)] = None
        scores = []
        for target in candidates:
            ids = self.route_ids(example, target)
            score = self.surface_score(tables, ids, target == example.page.sentence)
            if score is None:
                raise ValueError("Shortlisted surface has no edit route")
            scores.append(score)
        choice = int(torch.stack(scores).argmax())
        return tuple(candidates)[choice], tuple(candidates)
