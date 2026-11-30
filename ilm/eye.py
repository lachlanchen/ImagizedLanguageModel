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

    @staticmethod
    def _upright_marginal(x, slant, pad):
        """The ink of x (N, H, W) summed along columns after every point at height
        dy above the centre of the ink is moved sideways by -slant * dy: (N, W + 2 * pad).
        With slant 0 this is the plain column sum, padded."""
        n, h, w = x.shape
        ink = x.sum((1, 2)).clamp_min(1e-12)
        rows = torch.arange(h, dtype=torch.float32) + 0.5
        my = (x * rows[None, :, None]).sum((1, 2)) / ink
        b = torch.arange(w, dtype=torch.float32)[None, None, :] - slant * (rows[None, :, None] - my[:, None, None]) + pad
        k0 = b.floor()
        f = b - k0
        k0 = k0.long()
        out = torch.zeros(n, w + 2 * pad)
        out.scatter_add_(1, k0.clamp(0, w + 2 * pad - 1).reshape(n, -1), (x * (1 - f)).reshape(n, -1))
        out.scatter_add_(1, (k0 + 1).clamp(0, w + 2 * pad - 1).reshape(n, -1), (x * f).reshape(n, -1))
        return out, my

    def frame(self, x, slant=0.0):
        """x: (N, H, W) ink in [0, 1]. The cell resampled in cumulative-ink coordinates.
        A slant (experiment E49) is one more term of the same sampling grid: the frame
        is laid on the ink as it would stand upright, and the image is sampled once."""
        if self.alpha is None:
            return x
        n, h, w = x.shape
        sy = self._inverse_cdf(x.sum(2), self.alpha)
        if not slant:
            sx = self._inverse_cdf(x.sum(1), self.alpha)[:, None, :].expand(n, h, w)
        else:
            pad = w // 2
            m, my = self._upright_marginal(x, slant, pad)
            total = m.sum(1, keepdim=True)
            d = m.clone()
            d[:, pad : pad + w] += self.alpha * total / w
            d = torch.where(total > 0, d, torch.ones_like(d))
            c = torch.cat([torch.zeros(n, 1), torch.cumsum(d, 1)], 1)
            c = (c / c[:, -1:]).contiguous()
            u = ((torch.arange(w, dtype=torch.float32) + 0.5) / w).expand(n, w).contiguous()
            k = torch.searchsorted(c, u, right=True).clamp(1, w + 2 * pad) - 1
            lo, hi = torch.gather(c, 1, k), torch.gather(c, 1, k + 1)
            upright = k + (u - lo) / (hi - lo).clamp_min(1e-12) - pad
            sx = upright[:, None, :] + slant * (sy[:, :, None] - my[:, None, None])
        grid = torch.stack([sx * 2 / w - 1, (sy * 2 / h - 1)[:, :, None].expand(n, h, w)], -1)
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

    def pose(self, x, slant=0.0):
        """Where the ink sits and how large it is: the positions (fractions of the
        cell) at which 5%, 50% and 95% of the ink has been passed, along x then y.
        With a slant, along x the ink is taken as it would stand upright."""
        out = []
        w0 = x.shape[2]
        pad = w0 // 2 if slant else 0
        for marginal in ((self._upright_marginal(x, slant, pad)[0] if slant else x.sum(1)), x.sum(2)):
            n, w = marginal.shape
            total = marginal.sum(1, keepdim=True)
            d = torch.where(total > 0, marginal, torch.ones_like(marginal))
            c = torch.cat([torch.zeros(n, 1), torch.cumsum(d, 1)], 1)
            c = (c / c[:, -1:]).contiguous()
            u = torch.tensor([0.05, 0.5, 0.95]).expand(n, 3).contiguous()
            k = torch.searchsorted(c, u, right=True).clamp(1, w) - 1
            lo, hi = torch.gather(c, 1, k), torch.gather(c, 1, k + 1)
            q = k + (u - lo) / (hi - lo).clamp_min(1e-12)
            out.append((q - (w - w0) / 2) / w0 if w != x.shape[1] or slant else q / w)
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
    def look(self, cells, slant=0.0, chunk=4096):
        """cells: (N, 32, 32) ink, 0..255. Returns the shape description (unit
        vectors) with the six pose numbers appended. slant: the page's slant
        (`page_slant`), taken out inside the frame."""
        out = []
        for a in range(0, len(cells), chunk):
            x = torch.from_numpy(np.ascontiguousarray(cells[a : a + chunk])).float() / 255
            if self.thin_strokes:
                x = self.thin(x)
            out.append(torch.cat([F.normalize(self.pool(self.planes(self.frame(x, slant))), dim=-1), self.pose(x, slant)], 1))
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


def slant_moments(cells, chunk=8192):
    """Per cell, the ink-weighted sums about the cell's own centre of ink of
    (x - mx)(y - my) and of (y - my)^2. cells: (N, H, W) ink, 0..255."""
    sxy, syy = np.zeros(len(cells)), np.zeros(len(cells))
    for a in range(0, len(cells), chunk):
        x = torch.from_numpy(np.ascontiguousarray(cells[a : a + chunk])).double() / 255
        n, h, w = x.shape
        ys, xs = torch.arange(h, dtype=torch.float64)[None, :, None], torch.arange(w, dtype=torch.float64)[None, None, :]
        ink = x.sum((1, 2)).clamp_min(1e-12)
        my, mx = (x * ys).sum((1, 2)) / ink, (x * xs).sum((1, 2)) / ink
        dy = ys - my[:, None, None]
        sxy[a : a + chunk] = (x * (xs - mx[:, None, None]) * dy).sum((1, 2)).numpy()
        syy[a : a + chunk] = (x * dy * dy).sum((1, 2)).numpy()
    return sxy, syy


def slant(moments, weights=None):
    """The slant of a set of cells: the slope giving a point's x from its y, pooled
    over all their ink. Shearing every cell by t changes it by exactly t
    (`pooled_slant_equivariant` in the Lean files)."""
    sxy, syy = moments
    w = np.ones(len(sxy)) if weights is None else np.asarray(weights, np.float64)
    return float((w * sxy).sum() / max((w * syy).sum(), 1e-12))


@torch.no_grad()
def deslant(cells, t, chunk=4096):
    """Every cell sheared back by t about its centre of ink (a point at height dy
    above the centre moves sideways by -t * dy), then centred sideways on its ink.
    cells: (N, H, W) uint8; returns the same shape and type."""
    if abs(t) < 1e-9:
        return cells
    out = np.zeros_like(cells)
    for a in range(0, len(cells), chunk):
        x = torch.from_numpy(np.ascontiguousarray(cells[a : a + chunk])).float() / 255
        n, h, w = x.shape
        ys = torch.arange(h, dtype=torch.float32)
        ink = x.sum((1, 2)).clamp_min(1e-12)
        my = (x * ys[None, :, None]).sum((1, 2)) / ink
        wide = F.pad(x, (w // 2, w // 2))
        W = wide.shape[-1]
        src = torch.arange(W, dtype=torch.float32)[None, None, :] + t * (ys[None, :, None] - my[:, None, None])
        grid = torch.stack([(src + 0.5) * 2 / W - 1, ((ys + 0.5) * 2 / h - 1)[None, :, None].expand(n, h, W)], -1)
        y = F.grid_sample(wide[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
        col = y.amax(1) > 0.02 * y.amax((1, 2), keepdim=False)[:, None].clamp_min(1e-6)
        idx = torch.arange(W)[None].expand(n, W)
        lo = torch.where(col, idx, torch.full_like(idx, W)).amin(1)
        hi = torch.where(col, idx, torch.full_like(idx, -1)).amax(1)
        start = (((lo + hi + 1) / 2).round().long() - w // 2).clamp(0, W - w)
        take = start[:, None] + torch.arange(w)[None]
        out[a : a + chunk] = (torch.gather(y, 2, take[:, None, :].expand(n, h, w)) * 255).round().clamp(0, 255).numpy().astype(cells.dtype)
    return out


def by_sign(queries, prototypes, n_signs, labels=None, match=None, chunk=1024):
    """The similarity of each query to every sign, (N, n_signs): to the sign's
    prototype or, with labels, to the best of its prototypes (-2 for a sign with none)."""
    out = np.full((len(queries), n_signs), -2.0, np.float32)
    if labels is not None:
        order = np.argsort(labels, kind="stable")
        cut = np.flatnonzero(np.r_[True, labels[order][1:] != labels[order][:-1]])
    for a in range(0, len(queries), chunk):
        S = (queries[a : a + chunk] @ prototypes.T if match is None else match(queries[a : a + chunk], prototypes)).numpy()
        if labels is None:
            out[a : a + chunk] = S
        else:
            out[a : a + chunk, labels[order][cut]] = np.maximum.reduceat(S[:, order], cut, axis=1)
    return out


def page_slant(cells, reference=0.0):
    """The slant of a page from its inked cells, less the reader's reference."""
    inked = cells.reshape(len(cells), -1).max(1) > 0
    return slant(slant_moments(cells[inked])) - reference if inked.any() else 0.0
