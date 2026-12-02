"""Encode an ordered strip of imaged language and point to a pictured field on a page."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class OpticalRequestEncoder(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(256, width), nn.LayerNorm(width))
        self.fragment = nn.Conv1d(width, width, 5, padding=2)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    4,
                    3 * width,
                    dropout=0.05,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(2)
            ]
        )
        self.pool = nn.Linear(width, 1)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))

    def forward(self, optical, lengths):
        position = torch.arange(optical.shape[1], device=optical.device)
        mask = position[None] >= lengths[:, None]
        x = self.project(optical).masked_fill(mask[:, :, None], 0)
        x = x + F.gelu(self.fragment(x.transpose(1, 2)).transpose(1, 2))
        frequency = torch.exp(
            -math.log(10000)
            * torch.arange(0, x.shape[-1], 2, device=x.device)
            / x.shape[-1]
        )
        phase = position[:, None] * frequency[None]
        x = x + torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=mask)
        score = self.pool(x).squeeze(-1).masked_fill(mask, -torch.inf)
        return F.normalize(
            self.output((x * score.softmax(1).unsqueeze(-1)).sum(1)), dim=-1
        )
