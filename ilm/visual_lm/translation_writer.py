"""Pictured Chinese-to-English translation with a predicted sentence vector."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ilm.visual_lm import usage_writer as motor
from scripts import write_visual_usage as native


CONFIG = motor.Config(width=256, heads=4, layers=3, ff=768, dropout=0.1, max_len=256)
DIM, LIMIT = 1024, 192


class AlignmentWriter(motor.Writer):
    def __init__(self, inventory, cfg=CONFIG):
        super().__init__(inventory, cfg)
        self.project = nn.Linear(cfg.width, DIM)
        self.slot = nn.Sequential(nn.Linear(DIM, cfg.width), nn.LayerNorm(cfg.width))

    def context(self, src):
        memory, mask = super().encode(src)
        valid = (~mask).unsqueeze(-1)
        pooled = (memory * valid).sum(1) / valid.sum(1)
        vector = F.normalize(self.project(pooled).float(), dim=-1)
        slot = self.slot(vector).unsqueeze(1)
        return (
            torch.cat((memory, slot), dim=1),
            F.pad(mask, (0, 1), value=False),
            vector,
        )


@dataclass
class Condition:
    memory: torch.Tensor
    mask: torch.Tensor
    vector: np.ndarray


class Translator:
    """CPU inference uses only source intensities and the terminal student."""

    def __init__(self, model, inventory):
        self.model = model.eval()
        self.inventory = inventory
        self.labels = (
            None,
            *(motor.key(inventory.blobs[i - motor.OFFSET]) for i in inventory.output),
        )

    @classmethod
    def load(cls, directory, device="cpu"):
        return cls(*AlignmentWriter.load(directory, device))

    @torch.inference_mode()
    def condition(self, source_png):
        keys, palette = native.native(source_png)
        if not keys or len(keys) > self.model.cfg.max_len:
            raise ValueError("Source outside native positional bank")
        if any(k not in self.inventory.ids for k in keys):
            self.inventory.add(keys, palette)
            self.model.update_ink(self.inventory)
        src = motor.pad([self.inventory.ids_of(keys)], self.model.emb.weight.device)
        memory, mask, vec = self.model.context(src)
        return Condition(memory, mask, vec[0].cpu().numpy().copy())

    def _next(self, state, ids):
        prefix = motor.pad([(motor.BOS, *ids)], state.memory.device)
        return self.model.decode(state.memory, state.mask, prefix)[0, -1].float()

    @torch.inference_mode()
    def next_logits(self, state, prefix_keys=()):
        if len(prefix_keys) > LIMIT:
            raise ValueError("Prefix exceeds the 192-cell motor limit")
        return (
            self._next(state, self.inventory.ids_of(prefix_keys)).cpu().numpy().copy()
        )

    def next_probabilities(self, state, prefix_keys=()):
        """Return known event masses in labels order and residual physical escape mass."""
        logits = self.next_logits(state, prefix_keys).astype(np.float64)
        probs = np.exp(logits - logits.max())
        return probs * ((1 - motor.ESCAPE) / probs.sum()), motor.ESCAPE

    def render(self, keys):
        ids = self.inventory.ids_of(keys)
        return native.png(
            motor.image_from_ink([self.inventory.blobs[i - motor.OFFSET] for i in ids])
        )

    @torch.inference_mode()
    def free(self, state):
        indices = []
        keys = []
        while True:
            idx = int(self._next(state, indices).argmax())
            if idx == 0:
                return self.render(keys), "eos", len(keys)
            if len(keys) == LIMIT:
                return self.render(keys), "cap", len(keys)
            indices.append(self.inventory.output[idx - 1])
            keys.append(self.labels[idx])
