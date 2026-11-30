"""The reading eye: a fixed description of a written cell that does not change with
the things typefaces change. It has no trained weight.

1. Cumulative-ink frame: along each axis a position becomes the share of ink before
   it, so the description ignores where the sign sits, how large or wide it is, and
   how its proportions are stretched (the map that sends the ink's distribution along
   an axis to the uniform one; `cumulative_coordinate_invariant` in the Lean files).
2. Stroke directions: the gradient is split by direction, which does not depend on
   the weight or contrast of the ink.
3. Local pooling: each direction plane is blurred and sampled coarsely, which
   tolerates the small displacements that are left.

A sign is known by the description of one canonical cell; other forms are matched to
it by cosine. Forms that cannot be derived from print (a hand, an old script) are
learned by storing the mean description of a few examples: no gradient step.
"""

import math

import numpy as np
import torch
from torch.nn import functional as F


class Eye:
    def __init__(self, alpha=0.25, directions=8, power=0.5, sigma=1.5, grid=8):
        """alpha: background share in the cumulative-ink frame (None: no resampling);
        directions: 8 signed directions or 4 orientations; power: exponent on the
        gradient magnitude; sigma: blur in pixels; grid: samples per side. The
        defaults are the setting experiment E39 fixed on development faces
        (references/evidence/e39_reading_eye/design.json)."""
        self.alpha, self.directions, self.power, self.sigma, self.grid = alpha, directions, power, sigma, grid
        k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
        self.sobel = torch.stack([k, k.T])[:, None]
        r = max(1, math.ceil(3 * sigma))
        g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
        self.gauss = (g / g.sum())[None, None]

    @staticmethod
    def _inverse_cdf(marginal, alpha):
        """For each image and each output position: the source position (in pixel
        edges, 0..W) at which the cumulative ink, with background alpha, reaches it."""
        n, w = marginal.shape
        total = marginal.sum(1, keepdim=True)
        d = marginal + alpha * total / w
        d = torch.where(total > 0, d, torch.ones_like(d))
        c = torch.cat([torch.zeros(n, 1), torch.cumsum(d, 1)], 1)
        c = c / c[:, -1:]
        u = ((torch.arange(w, dtype=torch.float32) + 0.5) / w).expand(n, w).contiguous()
        k = torch.searchsorted(c.contiguous(), u, right=True).clamp(1, w) - 1
        lo, hi = torch.gather(c, 1, k), torch.gather(c, 1, k + 1)
        return k + (u - lo) / (hi - lo).clamp_min(1e-12)

    def frame(self, x):
        """x: (N, H, W) ink in [0, 1]. The cell resampled in cumulative-ink coordinates."""
        if self.alpha is None:
            return x
        n, h, w = x.shape
        sx = self._inverse_cdf(x.sum(1), self.alpha) * 2 / w - 1
        sy = self._inverse_cdf(x.sum(2), self.alpha) * 2 / h - 1
        grid = torch.stack([sx[:, None, :].expand(n, h, w), sy[:, :, None].expand(n, h, w)], -1)
        return F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]

    def planes(self, x):
        """Gradient magnitude of x (N, H, W), split by direction into (N, D, H, W)."""
        g = F.conv2d(x[:, None], self.sobel, padding=1)
        gx, gy = g[:, 0], g[:, 1]
        m = (gx ** 2 + gy ** 2 + 1e-12).sqrt() ** self.power
        d = self.directions
        period = 2 * math.pi if d == 8 else math.pi
        t = (torch.atan2(gy, gx) % period) / (period / d)
        k0 = t.floor()
        f = t - k0
        k0 = k0.long() % d
        out = torch.zeros(x.shape[0], d, *x.shape[1:])
        out.scatter_add_(1, k0[:, None], (m * (1 - f))[:, None])
        out.scatter_add_(1, ((k0 + 1) % d)[:, None], (m * f)[:, None])
        return out

    def pool(self, p):
        n, d, h, w = p.shape
        r = self.gauss.shape[-1] // 2
        p = p.reshape(n * d, 1, h, w)
        p = F.conv2d(F.conv2d(p, self.gauss[..., None, :], padding=(0, r)), self.gauss[..., :, None], padding=(r, 0))
        return F.avg_pool2d(p, h // self.grid).reshape(n, -1)

    @torch.no_grad()
    def describe(self, cells, chunk=4096):
        """cells: (N, 32, 32) ink, 0..255. Returns unit vectors (N, D * grid * grid)."""
        out = []
        for a in range(0, len(cells), chunk):
            x = torch.from_numpy(np.ascontiguousarray(cells[a : a + chunk])).float() / 255
            out.append(F.normalize(self.pool(self.planes(self.frame(x))), dim=-1))
        return torch.cat(out) if out else torch.zeros(0, self.directions * self.grid ** 2)


def nearest(queries, prototypes, labels=None, k=16, chunk=4096):
    """The k most similar prototypes of each query (their labels if given) and the
    similarities, best first. With labels, a sign that has several prototypes is
    listed once, at its best."""
    cand, sim = np.zeros((len(queries), k), np.int64), np.zeros((len(queries), k), np.float32)
    for a in range(0, len(queries), chunk):
        S = (queries[a : a + chunk] @ prototypes.T).numpy()
        if labels is not None and len(labels) != len(np.unique(labels)):
            best = np.full((S.shape[0], int(labels.max()) + 1), -2.0, np.float32)
            order = np.argsort(labels, kind="stable")
            cut = np.flatnonzero(np.r_[True, labels[order][1:] != labels[order][:-1]])
            best[:, labels[order][cut]] = np.maximum.reduceat(S[:, order], cut, axis=1)
            S, ids = best, None
        else:
            ids = labels
        part = np.sort(np.argpartition(-S, k, axis=1)[:, :k], axis=1)
        ps = np.take_along_axis(S, part, 1)
        o = np.argsort(-ps, axis=1, kind="stable")  # equal similarities: the sign listed first, as argmax does
        top = np.take_along_axis(part, o, 1)
        cand[a : a + chunk], sim[a : a + chunk] = (top if ids is None else ids[top]), np.take_along_axis(ps, o, 1)
    return cand, sim
