"""A local visual expression reader with a directional field for selecting its scope."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from ilm.visual_lm.origin_prose import cell_densities

OPERATIONS = ("origin", "term", "language", "gloss", "oracle", "bronze", "seal")


class ScopeField(nn.Module):
    def __init__(self, persistent):
        super().__init__()
        self.persistent = persistent
        self.eye = nn.Conv1d(64, 64, 5, padding=2)
        self.expression = nn.Conv1d(64, 64, 5, padding=2)
        self.field_type = nn.Linear(64, len(OPERATIONS))
        self.direction = nn.Linear(64, 8)
        self.scope = nn.Sequential(nn.Linear(64 + 64, 48), nn.GELU(), nn.Linear(48, 1))

    @staticmethod
    def past(signals):
        """Normalized exponential fields on the complete prefix, using linear convolution."""
        n = signals.shape[1]
        length = 1 << (2 * n - 1).bit_length()
        times = torch.arange(n, device=signals.device, dtype=signals.dtype)
        scale = signals.new_tensor([2, 8, 32, 96])
        kernel = (-times[None] / scale[:, None]).exp() * (
            -torch.expm1(-1 / scale[:, None])
        )
        transformed = torch.fft.rfft(signals.transpose(1, 2), n=length)
        roots = torch.fft.rfft(kernel, n=length)
        filtered = torch.fft.irfft(transformed[:, :, None] * roots, n=length)[..., :n]
        return filtered.permute(0, 3, 1, 2).flatten(2)

    def forward(self, x, lengths):
        valid = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        first = torch.nn.functional.gelu(self.eye(x.transpose(1, 2))) * valid[:, None]
        local = torch.nn.functional.gelu(self.expression(first)).transpose(1, 2)
        mark = self.direction(local).tanh() * valid[:, :, None]
        if self.persistent:
            context = torch.cat(
                (self.past(mark), self.past(mark.flip((1,))).flip((1,))), -1
            )
        else:
            context = mark.repeat_interleave(4, -1).repeat(1, 1, 2)
        logits = self.scope(torch.cat((local, context), -1)).squeeze(-1)
        log_weight = logits.masked_fill(~valid, -torch.inf).log_softmax(1)
        type_logits = self.field_type(local)
        return (
            (log_weight.exp()[:, :, None] * type_logits).sum(1),
            log_weight,
            type_logits,
        )

    @torch.inference_mode()
    def inspect(self, ink):
        if not len(ink):
            raise ValueError("Empty question image")
        x = torch.from_numpy(cell_densities(ink))[None]
        logits, weight, types = self(x, torch.tensor([len(ink)]))
        return logits[0], weight[0].exp(), types[0]


def load_reader(path: Path):
    with safe_open(str(path), framework="pt") as f:
        mode = f.metadata()["field"]
    if mode not in ("local", "persistent"):
        raise ValueError("Unknown scope reader configuration")
    net = ScopeField(mode == "persistent")
    net.load_state_dict(load_file(str(path)))
    return net.eval()
