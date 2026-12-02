"""Select pictured evidence and recurrently compose an answer from physical glyphs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ilm.visual_lm.dictionary_parts import PartField
from ilm.visual_lm.lexical_request import OpticalRequestEncoder

STOP, SUBJECT, VALUE, FIRST_LITERAL = 0, 1, 2, 3


class LexicalClauseWriter(nn.Module):
    def __init__(self, atlas):
        super().__init__()
        self.register_buffer("atlas", atlas)
        self.eye = PartField(1).stem.requires_grad_(False)
        self.reader = OpticalRequestEncoder()
        n = len(atlas) + FIRST_LITERAL
        self.start = n
        self.history = nn.Embedding(n + 1, 64)
        self.initial = nn.Linear(96, 96)
        self.recurrent = nn.GRU(64 + 96, 96, batch_first=True)
        self.actions = nn.Linear(96, n)

    def optical(self, cells):
        return F.adaptive_avg_pool2d(
            self.eye(cells[:, None].float() / 255), (2, 2)
        ).flatten(1)

    def score_question(self, features, lengths):
        # Inspect the same pool used by the released reader without changing its frozen source.
        scores = []
        handle = self.reader.pool.register_forward_hook(
            lambda m, args, result: scores.append(result)
        )
        try:
            q = self.reader(features, lengths)
        finally:
            handle.remove()
        position = torch.arange(features.shape[1], device=features.device)
        weight = (
            scores[0].squeeze(-1).masked_fill(position[None] >= lengths[:, None], -1e4)
        )
        return q, weight.log_softmax(1)

    def decode(self, key, history, state=None):
        if state is None:
            state = self.initial(key).tanh()[None]
        x = torch.cat(
            (self.history(history), key[:, None].expand(-1, history.size(1), -1)), -1
        )
        output, state = self.recurrent(x, state)
        return self.actions(output), state

    @torch.inference_mode()
    def program(self, key, limit=96):
        history = torch.full((1, 1), self.start, device=key.device)
        state = None
        actions = []
        for _ in range(limit):
            prediction, state = self.decode(key[None], history, state)
            history = prediction.argmax(-1)
            action = int(history.item())
            actions.append(action)
            if action == STOP:
                break
        return actions

    @torch.inference_mode()
    def read_images(self, strips):
        lengths = [len(strip) for strip in strips]
        if not lengths or min(lengths) < 1:
            raise ValueError("Each image must contain at least one glyph cell")
        device = self.atlas.device
        pixels = torch.from_numpy(np.concatenate(strips)).to(device)
        features = torch.cat([self.optical(batch) for batch in pixels.split(256)])
        padded = nn.utils.rnn.pad_sequence(features.split(lengths), batch_first=True)
        return self.reader(padded, torch.tensor(lengths, device=device))

    def emit(self, actions, heading, value):
        chunks = []
        atlas = self.atlas.detach().cpu().numpy()
        for a in actions:
            if a == STOP:
                break
            if a == SUBJECT:
                chunks.append(heading)
            elif a == VALUE:
                chunks.append(value)
            else:
                chunks.append(atlas[a - FIRST_LITERAL : a - FIRST_LITERAL + 1])
        return np.concatenate(chunks) if chunks else np.zeros((0, 32, 32), np.uint8)

    @torch.inference_mode()
    def answer(self, heading, question, keys, values):
        if (
            not len(heading)
            or not keys
            or len(keys) != len(values)
            or any(not len(v) for v in values)
        ):
            raise ValueError(
                "Supply a heading and corresponding nonempty key and value strips"
            )
        # Encode separately so changing the number of padded cells in another strip has no effect.
        q = self.read_images([question])[0]
        k = self.read_images(keys)
        row = int((k @ q).argmax().item())
        actions = self.program(k[row])
        return self.emit(actions, heading, values[row]), row, actions
