"""Relation-conditioned ranking over pictured lexical subjects and physical reply images."""

import torch
from torch import nn
from torch.nn import functional as F


def field(language, features, lengths):
    """Summarize optical evidence at the start, end and across the strip."""
    projected = language.project(features)
    states = language.forward_gru(projected)[0]
    mask = torch.arange(states.size(1), device=states.device)[None] < lengths[:, None]
    end = states[torch.arange(len(states), device=states.device), lengths - 1]
    avg = (states * mask[:, :, None]).sum(1) / lengths[:, None]
    return torch.cat((states[:, 0], end, avg), 1)


class GraphReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.subject = nn.Linear(384, 128)
        self.reply = nn.Linear(384, 128)
        self.question = nn.Sequential(
            nn.Linear(384, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 128)
        )

    def relation(self, question):
        return F.normalize(self.question(question), dim=-1)

    def query(self, subject, question):
        r = self.relation(question)
        return F.normalize(self.subject(subject) * (1 + 4 * r) + r * 6, dim=-1)

    def targets(self, pictures):
        return F.normalize(self.reply(pictures), dim=-1)
