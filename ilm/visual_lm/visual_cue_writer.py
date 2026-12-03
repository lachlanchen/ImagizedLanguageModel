"""A source-predicted native word distribution supplies one decoder memory position."""

import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file

from ilm.visual_lm.usage_writer import Config, Inventory, Writer


class CueWriter(Writer):
    def __init__(self, inventory, cfg, cue_words):
        super().__init__(inventory, cfg)
        self.cue_words = tuple(tuple(w) for w in cue_words)
        if (
            not self.cue_words
            or len(set(self.cue_words)) != len(self.cue_words)
            or not all(self.cue_words)
        ):
            raise ValueError("Expected distinct nonempty pictured words")
        self.cue_head = nn.Linear(cfg.width, len(self.cue_words))
        self.cue_values = nn.Parameter(torch.zeros(len(self.cue_words), cfg.width))
        self.cue_norm = nn.LayerNorm(cfg.width)

    def source_features(self, src):
        mem, mask = super().encode(src)
        visible = (~mask).unsqueeze(-1)
        pooled = (mem * visible).sum(dim=1) / visible.sum(dim=1).clamp_min(1)
        return mem, mask, self.cue_head(pooled)

    def cue_logits(self, src):
        return self.source_features(src)[2]

    def encode_with_cue(self, src):
        mem, mask, logits = self.source_features(src)
        distribution = torch.softmax(logits.float() / 0.5, dim=-1)
        slot = self.cue_norm(distribution @ self.cue_values)
        extended = torch.cat((mem, slot[:, None, :]), dim=1)
        return extended, torch.cat((mask, mask.new_zeros((len(src), 1))), dim=1), logits

    def encode(self, src):
        mem, mask, _ = self.encode_with_cue(src)
        return mem, mask

    def save(self, directory, inventory):
        super().save(directory, inventory)
        (Path(directory) / "cue_words.json").write_text(
            json.dumps(self.cue_words, separators=(",", ":")) + "\n"
        )

    @classmethod
    def from_parent(cls, directory, inv, cue_words):
        path = Path(directory)
        net = cls(
            inv,
            Config(**json.loads((path / "architecture.json").read_bytes())),
            cue_words,
        )
        parent = load_file(str(path / "writer.safetensors"))
        result = net.load_state_dict(parent, strict=False)
        if result.unexpected_keys or set(result.missing_keys) != {
            n for n, _ in net.named_parameters() if n.startswith("cue_")
        }:
            raise ValueError("Incomplete restore of original visual writer")
        with torch.no_grad():
            native = net.emb.weight + net.eye(net.ink[: net.known])
            for i, word in enumerate(net.cue_words):
                net.cue_values[i].copy_(native[list(inv.ids_of(word))].mean(dim=0))
        return net

    @classmethod
    def load(cls, directory, device="cpu"):
        directory = Path(directory)
        inv = Inventory.load(directory)
        net = cls(
            inv,
            Config(**json.loads((directory / "architecture.json").read_bytes())),
            json.loads((directory / "cue_words.json").read_bytes()),
        )
        net.load_state_dict(load_file(str(directory / "writer.safetensors")))
        return net.to(device).eval(), inv
