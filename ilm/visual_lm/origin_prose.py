"""A recurrent writer that reads pictured evidence again at each output decision."""

import math
import numpy as np
import torch
from torch import nn


def cell_densities(ink):
    """Mean ink in each 4x4 patch. Input is N grayscale cells with 255 denoting ink."""
    return (
        ink.reshape(-1, 8, 4, 8, 4).mean(axis=(2, 4), dtype=np.float32).reshape(-1, 64)
        / 255
    )


def field_summary(cells):
    if not len(cells):
        return np.zeros(256, np.float32)
    n = len(cells)
    return np.concatenate(
        [cells[n * i // 4 : (n * (i + 1) + 3) // 4].mean(0) for i in range(4)]
    )


class OriginProseWriter(nn.Module):
    def __init__(self, atlas, repeated, width=96):
        super().__init__()
        self.register_buffer("atlas", atlas)
        self.repeated = repeated
        self.width = width
        self.copy_start = 1 + len(atlas)
        self.start = self.copy_start + 4
        self.optical = nn.Sequential(
            nn.Linear(256, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.row = nn.Linear(width * 2, width)
        self.first_query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.initial = nn.Linear(width, width)
        self.literal_history = nn.Embedding(self.copy_start + 1, width)
        self.recurrent = nn.GRU(width * 2, width, batch_first=True)
        self.seek = nn.Linear(width, width)
        self.copy_bias = nn.Linear(width, 1)
        self.printer = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, self.copy_start)
        )

    def encode(self, question, keys, values, valid, first_target=None):
        q, k, v = (self.optical(a) for a in (question, keys, values))
        row = self.row(torch.cat((k, v), -1)).tanh()
        addresses = self.key(k)
        first = (self.first_query(q)[:, None] * addresses).sum(-1) / math.sqrt(
            self.width
        )
        first = first.masked_fill(~valid, -1e4)
        chosen = first.argmax(1) if first_target is None else first_target
        if not self.repeated:
            valid = valid & (
                torch.arange(valid.size(1), device=q.device)[None] == chosen[:, None]
            )
        return (q, row, addresses, valid), first

    def decode(self, memory, prev, state=None):
        q, rows, keys, valid = memory
        literal = self.literal_history(prev.clamp_max(self.copy_start))
        # The start marker has a separate meaning from every row copy.
        is_copy = (prev >= self.copy_start) & (prev < self.start)
        row_ids = (prev - self.copy_start).clamp(0, keys.shape[1] - 1)
        past_row = rows.gather(1, row_ids[:, :, None].expand(-1, -1, self.width))
        feed = torch.where(is_copy[:, :, None], past_row, literal)
        if state is None:
            state = self.initial(q).tanh()[None]
        x, state = self.recurrent(
            torch.cat((feed, q[:, None].expand_as(feed)), -1), state
        )
        pointer = (self.seek(x) @ keys.transpose(1, 2)) / math.sqrt(self.width)
        pointer = pointer.masked_fill(~valid[:, None], -1e4)
        attended = pointer.softmax(-1) @ rows
        return torch.cat(
            (self.printer(torch.cat((x, attended), -1)), pointer + self.copy_bias(x)),
            -1,
        ), state

    @torch.inference_mode()
    def write(self, q, keys, vals, limit=140, *, unique_sources=False):
        device = self.atlas.device

        def batch(strips):
            a = np.stack([field_summary(cell_densities(s)) for s in strips])
            return torch.from_numpy(a).to(device)

        if (
            not 1 <= len(keys) <= 4
            or len(keys) != len(vals)
            or any(not len(v) for v in vals)
        ):
            raise ValueError(
                "Supply one to four pictured evidence rows with their values"
            )
        mem, _ = self.encode(
            batch([q]),
            batch(keys)[None],
            batch(vals)[None],
            torch.ones((1, len(keys)), device=device, dtype=torch.bool),
        )
        prev = torch.tensor([[self.start]], device=device)
        state = None
        pieces = []
        path = []
        used = set()
        atlas = self.atlas.detach().cpu().numpy()
        for _ in range(limit):
            logits, state = self.decode(mem, prev, state)
            if unique_sources and used:
                logits[..., list(used)] = -torch.inf
            prev = logits.argmax(-1)
            action = int(prev.item())
            path.append(action)
            if action == 0:
                break
            if unique_sources and action >= self.copy_start:
                used.add(action)
            pieces.append(
                vals[action - self.copy_start]
                if action >= self.copy_start
                else atlas[action - 1 : action]
            )
        return (
            np.concatenate(pieces) if pieces else np.empty((0, 32, 32), np.uint8)
        ), path


class PageInventoryWriter(OriginProseWriter):
    """Condition every writing decision on a permutation-invariant visual overview of the labelled rows."""

    def __init__(self, atlas, inventory, width=96):
        super().__init__(atlas, repeated=True, width=width)
        self.inventory = inventory
        self.overview = nn.Linear(256, width, bias=False)

    def encode(self, question, keys, values, valid, first_target=None):
        memory, first = super().encode(question, keys, values, valid, first_target)
        q, rows, addresses, mask = memory
        overview = self.overview((keys * valid[:, :, None]).sum(1))
        return (q + float(self.inventory) * overview, rows, addresses, mask), first
