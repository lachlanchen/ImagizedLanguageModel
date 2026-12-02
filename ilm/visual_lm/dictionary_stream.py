"""One optical encoder for causal glyph prediction and question-conditioned span writing."""

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from ilm.visual_lm.dictionary_parts import PartField

SIDE = 32


def read_strip(path):
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"))
    h, w = gray.shape
    if h != SIDE or w % SIDE or not w:
        raise ValueError("Expected a single strip of 32 by 32 glyph cells")
    return (255 - gray).reshape(SIDE, -1, SIDE).transpose(1, 0, 2).copy()


def strip(cells):
    if not len(cells):
        raise ValueError("Empty glyph stream")
    return Image.fromarray(255 - np.concatenate(cells, axis=1))


class DictionaryStream(nn.Module):
    def __init__(self, alphabet):
        super().__init__()
        self.eye = PartField(1).stem.requires_grad_(False)
        self.project = nn.Sequential(nn.Linear(256, 96), nn.LayerNorm(96), nn.GELU())
        self.forward_gru = nn.GRU(96, 128, batch_first=True)
        self.next_shape = nn.Linear(128, alphabet)
        self.reverse_gru = nn.GRU(96, 96, batch_first=True)
        self.question_gru = nn.GRU(96, 64, batch_first=True)
        self.boundary = nn.Sequential(
            nn.Linear(128 + 96 + 64, 128), nn.GELU(), nn.Linear(128, 2)
        )

    def optical(self, cells):
        return F.adaptive_avg_pool2d(
            self.eye(cells[:, None].float() / 255), (2, 2)
        ).flatten(1)

    def language(self, features, state=None):
        h, state = self.forward_gru(self.project(features), state)
        return self.next_shape(h), state

    def spans(self, features, lengths, query, query_lengths):
        projected = self.project(features)
        forward = self.forward_gru(projected)[0]
        # Reverse each valid prefix in place, so padding cannot change its states.
        pos = torch.arange(features.size(1), device=features.device)[None, :]
        reverse = (lengths[:, None] - 1 - pos).clamp(min=0)

        def flip(x):
            return x.gather(1, reverse[:, :, None].expand(-1, -1, x.size(2)))

        backward = flip(self.reverse_gru(flip(projected))[0])
        qstates = self.question_gru(self.project(query))[0]
        q = qstates[torch.arange(len(query), device=query.device), query_lengths - 1]
        scores = self.boundary(
            torch.cat(
                (forward, backward, q[:, None].expand(-1, features.size(1), -1)), -1
            )
        )
        return scores.masked_fill(pos[:, :, None] >= lengths[:, None, None], -1e4)

    @staticmethod
    def choose(scores):
        # Enumerate only valid lengths, limiting memory to 40 scores per source position.
        starts = scores[:, :, 0]
        ends = F.pad(scores[:, :, 1], (0, 39), value=-1e4).unfold(1, 40, 1)
        best = (starts[:, :, None] + ends).flatten(1).argmax(1)
        return torch.stack((best // 40, best // 40 + best % 40), 1)
