"""Joint English four-cell image codec and Chinese-conditioned block predictor."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn

from ilm.visual_lm import usage_writer as glyph
from ilm.visual_lm.translation_writer import CONFIG, LIMIT
from scripts.write_visual_usage import open_png, png

BLOCK, DIM = 4, 64
POSITIONS = LIMIT // BLOCK + 1


def architecture(cfg=CONFIG):
    return dict(version=1, block=BLOCK, code_dim=DIM, cap=LIMIT, predictor=asdict(cfg))


def optical_inputs(blobs, device):
    """EOS at zero, physical glyphs in order, then a distinct terminal filler."""
    raw = np.zeros((len(blobs) + 2, 1026), np.float32)
    raw[0, -2] = 1
    raw[-1, -1] = 1
    if blobs:
        raw[1:-1, :1024] = (
            np.frombuffer(b"".join(blobs), np.uint8).reshape(-1, 1024) / 255.0
        )
    return torch.from_numpy(raw).to(device)


class EnglishCodec(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.optical = nn.Sequential(nn.Linear(1026, 64), nn.GELU())
        self.encoder = nn.Sequential(
            nn.Linear(256, 256), nn.GELU(), nn.Linear(256, DIM), nn.Tanh()
        )
        self.motor = nn.Sequential(
            nn.Linear(DIM, 256), nn.GELU(), nn.Linear(256, BLOCK * classes)
        )
        self.classes = classes

    def codes(self, features, indices):
        return self.encoder(features[indices].flatten(-2))

    def logits(self, codes):
        return self.motor(codes).unflatten(-1, (BLOCK, self.classes))


class Predictor(glyph.Writer):
    def __init__(self, inventory, cfg=CONFIG):
        super().__init__(inventory, cfg)
        del self.out
        self.causal = torch.ones((POSITIONS, POSITIONS), dtype=torch.bool).triu(1)
        self.bos = nn.Parameter(torch.zeros(1, 1, cfg.width))
        self.block_position = nn.Embedding(POSITIONS, cfg.width)
        self.history = nn.Linear(DIM, cfg.width)
        self.predict = nn.Sequential(
            nn.Linear(cfg.width, cfg.width),
            nn.GELU(),
            nn.Linear(cfg.width, DIM),
            nn.Tanh(),
        )

    def from_history(self, state, previous):
        memory, padding = state
        n = previous.size(1) + 1
        if n > POSITIONS:
            raise ValueError("Continuous history exceeds the block position bank")
        start = self.bos.expand(previous.size(0), -1, -1)
        inputs = torch.cat((start, self.history(previous)), 1)
        inputs = inputs + self.block_position.weight[:n]
        h = self.writer(
            inputs,
            memory,
            tgt_mask=self.causal[:n, :n],
            tgt_is_causal=True,
            memory_key_padding_mask=padding,
        )
        return self.predict(h)

    def forward(self, src, previous):
        return self.from_history(self.encode(src), previous)


def canonical_events(indices, filler):
    """First EOS remains visible as an event. All subsequent slots become filler."""
    eos = indices == 0
    return indices.masked_fill((eos.cumsum(-1) - eos.long()) > 0, filler)


class BlockTranslator:
    def __init__(self, codec, predictor, inventory):
        self.codec = codec.eval()
        self.predictor = predictor.eval()
        self.inventory = inventory
        self.device = predictor.bos.device
        self.blobs = [inventory.blobs[i - glyph.OFFSET] for i in inventory.output]
        self.labels = (None, *map(glyph.key, self.blobs))
        self.index = {k: i for i, k in enumerate(self.labels)}
        with torch.no_grad():
            self.features = self.codec.optical(optical_inputs(self.blobs, self.device))

    @classmethod
    def load(cls, directory, device="cpu"):
        path = Path(directory)
        cfg = json.loads((path / "architecture.json").read_bytes())
        spec = glyph.Config(**cfg["predictor"])
        if cfg != architecture(spec):
            raise ValueError("Incompatible block model architecture")
        inv = glyph.Inventory.load(path)
        codec, pred = EnglishCodec(len(inv.labels)), Predictor(inv, spec)
        for net, name in ((codec, "codec"), (pred, "predictor")):
            net.load_state_dict(load_file(str(path / (name + ".safetensors"))))
            net.to(device).eval()
        return cls(codec, pred, inv)

    @torch.inference_mode()
    def condition(self, source_png):
        keys, palette = glyph.read_image(open_png(source_png))
        if not keys or len(keys) > self.predictor.cfg.max_len:
            raise ValueError("Source outside native position range")
        if any(k not in self.inventory.ids for k in keys):
            self.inventory.add(keys, palette)
            self.predictor.update_ink(self.inventory)
        return self.predictor.encode(
            glyph.pad([self.inventory.ids_of(keys)], self.device)
        )

    def _next(self, state, previous):
        return self.predictor.from_history(state, previous)[0, -1]

    @torch.inference_mode()
    def next_block(self, state, prior_vectors):
        previous = torch.as_tensor(
            prior_vectors, dtype=torch.float32, device=self.device
        ).reshape(1, -1, DIM)
        return self._next(state, previous).cpu().numpy().copy()

    @torch.inference_mode()
    def block_logits(self, blocks):
        codes = torch.as_tensor(
            blocks, dtype=torch.float32, device=self.device
        ).reshape(-1, DIM)
        return self.codec.logits(codes).cpu().numpy()

    def render(self, keys):
        return png(glyph.image_from_ink([self.blobs[self.index[k] - 1] for k in keys]))

    def _draw(self, events):
        return png(glyph.image_from_ink([self.blobs[i - 1] for i in events]))

    @torch.inference_mode()
    def generate(self, source_png):
        state = self.condition(source_png)
        history = self.features.new_empty((1, 0, DIM))
        vectors, choices, drawn = [], [], []
        while True:
            code = self._next(state, history)
            vectors.append(code.cpu().numpy())
            indices = self.codec.logits(code).argmax(-1)
            for i in indices.tolist():
                choices.append(i)
                if i == 0 or len(drawn) == LIMIT:
                    return dict(
                        png=self._draw(drawn),
                        stop="eos" if i == 0 else "cap",
                        length=len(drawn),
                        blocks=np.stack(vectors),
                        choices=choices,
                    )
                drawn.append(i)
            feedback = self.codec.codes(self.features, indices)
            history = torch.cat((history, feedback.reshape(1, 1, DIM)), 1)

    def _target(self, raw):
        im = open_png(raw)
        if im.mode == "L" and im.size == (1, 32) and im.getextrema() == (255, 255):
            keys, palette = (), {}
        else:
            keys, palette = glyph.read_image(im)
        indices = [self.index.get(k, -2) for k in keys] + [0]
        indices.extend([-1] * (-len(indices) % BLOCK))
        indices = np.asarray(indices, np.int64).reshape(-1, BLOCK)
        features = self.features
        local = {k: i for k, i in self.index.items()}
        unknown = list(dict.fromkeys(k for k in keys if k not in local))
        if unknown:
            extra = optical_inputs([palette[k] for k in unknown], self.device)[1:-1]
            local.update((k, len(features) + i) for i, k in enumerate(unknown))
            features = torch.cat((features, self.codec.optical(extra)))
        actual = [local[k] for k in keys] + [0]
        actual.extend([len(self.labels)] * (-len(actual) % BLOCK))
        rows = torch.as_tensor(actual, device=self.device).reshape(-1, BLOCK)
        # The same single-block arithmetic as generation preserves emitted-prefix parity.
        codes = torch.stack([self.codec.codes(features, r) for r in rows])
        return codes, indices, keys

    @torch.inference_mode()
    def reconstruct(self, target_png):
        codes, indices, keys = self._target(target_png)
        logits = torch.stack([self.codec.logits(c) for c in codes]).cpu().numpy()
        valid = indices != -1
        events = logits.argmax(-1).ravel().tolist()
        drawn, stop = [], "no_eos"
        for i in events:
            if i == 0:
                stop = "eos"
                break
            if len(drawn) == LIMIT:
                stop = "cap"
                break
            drawn.append(i)
        unknown = np.flatnonzero(indices.flatten() == -2).tolist()
        return dict(
            png=self._draw(drawn),
            stop=stop,
            length=len(drawn),
            admissible=not unknown and len(keys) <= LIMIT,
            unknown_positions=unknown,
            length_censored=len(keys) > LIMIT,
            gold_blocks=codes.cpu().numpy(),
            logits=logits,
            target_indices=indices,
            valid=valid,
        )

    @torch.inference_mode()
    def diagnose(self, source_png, target_png):
        result = self.reconstruct(target_png)
        state = self.condition(source_png)
        gold = result["gold_blocks"]
        pred = np.full_like(gold, np.nan)
        logits = np.full_like(result["logits"], np.nan)
        n = min(len(gold), POSITIONS)
        for i in range(n):
            pred[i] = self.next_block(state, gold[:i])
            logits[i] = (
                self.codec.logits(torch.as_tensor(pred[i], device=self.device))
                .cpu()
                .numpy()
            )
        available = np.arange(len(gold)) < n
        return dict(
            **result,
            predicted_blocks=pred,
            predicted_valid=available,
            predicted_logits=logits,
            local_gold_prefix_logits=logits,
        )
