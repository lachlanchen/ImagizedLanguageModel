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
    def __init__(self, alpha=0.25, directions=8, power=0.5, sigma=1.5, grid=8, pose_weight=0.0, thin=False):
        """alpha: background share in the cumulative-ink frame (None: no resampling);
        directions: 8 signed directions or 4 orientations; power: exponent on the
        gradient magnitude; sigma: blur in pixels; grid: samples per side. The
        defaults are the setting experiment E39 fixed on development faces
        (references/evidence/e39_reading_eye/design.json). pose_weight and thin
        belong to `look` and `match` (experiment E40): the weight of where the ink
        sits and how large it is, and whether strokes are thinned to one pixel
        first so that ink is measured by length."""
        self.alpha, self.directions, self.power, self.sigma, self.grid = alpha, directions, power, sigma, grid
        self.pose_weight, self.thin_strokes = pose_weight, thin
        t = torch.exp(-torch.arange(-2, 3, dtype=torch.float32) ** 2 / (2 * 0.7 ** 2))
        self.soften = (t / t.sum())[None, None]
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

    @staticmethod
    def pose(x):
        """Where the ink sits and how large it is: the positions (fractions of the
        cell) at which 5%, 50% and 95% of the ink has been passed, along x then y."""
        out = []
        for marginal in (x.sum(1), x.sum(2)):
            n, w = marginal.shape
            total = marginal.sum(1, keepdim=True)
            d = torch.where(total > 0, marginal, torch.ones_like(marginal))
            c = torch.cat([torch.zeros(n, 1), torch.cumsum(d, 1)], 1)
            c = (c / c[:, -1:]).contiguous()
            u = torch.tensor([0.05, 0.5, 0.95]).expand(n, 3).contiguous()
            k = torch.searchsorted(c, u, right=True).clamp(1, w) - 1
            lo, hi = torch.gather(c, 1, k), torch.gather(c, 1, k + 1)
            out.append((k + (u - lo) / (hi - lo).clamp_min(1e-12)) / w)
        return torch.cat(out, 1)

    def thin(self, x, threshold=0.25, rounds=24):
        """Every stroke thinned to one pixel (Zhang and Suen's rule), then softened
        slightly, so that ink is measured by the length of the strokes."""
        b = F.pad((x > threshold).float(), (1, 1, 1, 1))
        for _ in range(rounds):
            changed = False
            for step in (0, 1):
                p2, p3, p4, p5 = b[:, :-2, 1:-1], b[:, :-2, 2:], b[:, 1:-1, 2:], b[:, 2:, 2:]
                p6, p7, p8, p9 = b[:, 2:, 1:-1], b[:, 2:, :-2], b[:, 1:-1, :-2], b[:, :-2, :-2]
                ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
                count = sum(ring[:8])
                turns = sum(((ring[i] == 0) & (ring[i + 1] == 1)).float() for i in range(8))
                ends = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0) if step == 0 else (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
                gone = (b[:, 1:-1, 1:-1] == 1) & (count >= 2) & (count <= 6) & (turns == 1) & ends
                if gone.any():
                    changed = True
                    b = F.pad(b[:, 1:-1, 1:-1] * (~gone).float(), (1, 1, 1, 1))
            if not changed:
                break
        y = b[:, None, 1:-1, 1:-1]
        y = F.conv2d(F.conv2d(y, self.soften[..., None, :], padding=(0, 2)), self.soften[..., :, None], padding=(2, 0))
        return (y[:, 0] / y.amax((1, 2, 3), keepdim=True)[:, 0].clamp_min(1e-6)).clamp(0, 1)

    @torch.no_grad()
    def look(self, cells, chunk=4096):
        """cells: (N, 32, 32) ink, 0..255. Returns the shape description (unit
        vectors) with the six pose numbers appended."""
        out = []
        for a in range(0, len(cells), chunk):
            x = torch.from_numpy(np.ascontiguousarray(cells[a : a + chunk])).float() / 255
            if self.thin_strokes:
                x = self.thin(x)
            out.append(torch.cat([F.normalize(self.pool(self.planes(self.frame(x))), dim=-1), self.pose(x)], 1))
        return torch.cat(out) if out else torch.zeros(0, self.directions * self.grid ** 2 + 6)

    def match(self, seen, known):
        """Similarity of looked-at cells to known ones: cosine of the shapes minus
        pose_weight times the squared distance between the poses."""
        qs, qp, ks, kp = seen[:, :-6], seen[:, -6:], known[:, :-6], known[:, -6:]
        if not self.pose_weight:
            return qs @ ks.T
        return qs @ ks.T - self.pose_weight * ((qp ** 2).sum(1, keepdim=True) + (kp ** 2).sum(1)[None] - 2 * qp @ kp.T)

    @torch.no_grad()
    def describe(self, cells, chunk=4096):
        """cells: (N, 32, 32) ink, 0..255. Returns unit vectors (N, D * grid * grid)."""
        out = []
        for a in range(0, len(cells), chunk):
            x = torch.from_numpy(np.ascontiguousarray(cells[a : a + chunk])).float() / 255
            out.append(F.normalize(self.pool(self.planes(self.frame(x))), dim=-1))
        return torch.cat(out) if out else torch.zeros(0, self.directions * self.grid ** 2)


def nearest(queries, prototypes, labels=None, k=16, chunk=1024, match=None):
    """The k most similar prototypes of each query (their labels if given) and the
    similarities, best first. With labels, a sign that has several prototypes is
    listed once, at its best. `match` (default: inner product) gives the similarity."""
    cand, sim = np.zeros((len(queries), k), np.int64), np.zeros((len(queries), k), np.float32)
    for a in range(0, len(queries), chunk):
        S = (queries[a : a + chunk] @ prototypes.T if match is None else match(queries[a : a + chunk], prototypes)).numpy()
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
