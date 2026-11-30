"""The font-independent layer as a tool: any form of a sign, as a 32x32 cell, to its
nearest canonical signs (experiments E30 and E33).

The layer is a small encoder trained to bring every form of a character close to
its canonical printed cell. It returns candidates with similarities; the reader's
context chooses among them (`ilm.reader.Reader.read_page(..., layer=...)`), because
shape alone cannot settle a form that two signs share.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TAU = 0.07


class Encoder(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU())
        self.lin = nn.Linear(128 * 16, d)

    def forward(self, x):
        return F.normalize(self.lin(self.net(x).flatten(1)), dim=-1)


class FormLayer:
    def __init__(self, path, canonical_cells):
        """`path`: a directory holding encoder.safetensors (or the file itself);
        `canonical_cells`: (signs, 32, 32) ink of the canonical form of every sign."""
        from safetensors.torch import load_file

        path = Path(path)
        self.enc = Encoder().eval()
        self.enc.load_state_dict(load_file(path / "encoder.safetensors" if path.is_dir() else path))
        self.gallery = self.embed(canonical_cells)

    @torch.no_grad()
    def embed(self, cells, chunk=2048):
        x = torch.from_numpy(np.ascontiguousarray(cells)).float().div(255).unsqueeze(1)
        return torch.cat([self.enc(x[i : i + chunk]) for i in range(0, len(x), chunk)])

    def candidates(self, cells, k=16, chunk=2048):
        """The k nearest canonical signs of each cell and their similarities, best first."""
        cand, sim = np.zeros((len(cells), k), np.int64), np.zeros((len(cells), k), np.float32)
        for a in range(0, len(cells), chunk):
            S = (self.embed(cells[a : a + chunk]) @ self.gallery.T).numpy()
            part = np.argpartition(-S, k, axis=1)[:, :k]
            ps = np.take_along_axis(S, part, 1)
            o = np.argsort(-ps, axis=1)
            cand[a : a + chunk], sim[a : a + chunk] = np.take_along_axis(part, o, 1), np.take_along_axis(ps, o, 1)
        return cand, sim
