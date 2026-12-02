"""Identify which of four visual dictionary requests to pass to a frozen writer."""
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from ilm.visual_lm.dictionary_stream import read_strip
from ilm.visual_lm.origin_prose import cell_densities, field_summary


class OpticalQuestion(nn.Module):
    def __init__(self, ordered):
        super().__init__()
        self.ordered = ordered
        if ordered:
            self.local = nn.Sequential(
                nn.Conv1d(64, 80, 5, padding=2), nn.GELU(),
                nn.Conv1d(80, 80, 5, padding=2), nn.GELU(),
            )
            self.classifier = nn.Linear(80, 4)
        else:
            self.classifier = nn.Sequential(nn.Linear(256, 192), nn.GELU(), nn.Linear(192, 4))

    def features(self, ink):
        if not len(ink):
            raise ValueError("A question strip must contain at least one glyph cell")
        cells = cell_densities(ink)
        return cells if self.ordered else field_summary(cells)[None, :]

    def forward(self, x, lengths):
        if not self.ordered:
            return self.classifier(x[:, 0])
        valid = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        hidden = x.transpose(1, 2)
        # Clear padding between convolutions so batch length cannot change a reply.
        for layer in self.local:
            hidden = layer(hidden) * valid[:, None, :]
        return self.classifier(hidden.masked_fill(~valid[:, None, :], -torch.inf).amax(2))

    @torch.inference_mode()
    def choose(self, ink):
        x = torch.from_numpy(self.features(ink))[None]
        return int(self(x, torch.tensor([x.size(1)])).argmax(1).item())


def load_router(path):
    path = Path(path)
    with safe_open(str(path), framework="pt") as weights:
        mode = weights.metadata()["features"]
    if mode not in ("ordered", "quarters"):
        raise ValueError("Unknown optical question reader")
    model = OpticalQuestion(mode == "ordered")
    model.load_state_dict(load_file(str(path)))
    cues = [read_strip(path.parent / "cues" / f"{i}.png") for i in range(4)]
    return model.eval(), cues
