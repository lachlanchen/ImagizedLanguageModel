"""Two-stage exemplar search for the fixed 324+96 dimensional seal reader."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ilm.seal_gloss import canonical
from ilm.seal_gloss_reader import dots


# Conservative absolute allowance for IEEE binary64 round-to-nearest on the
# bounded inputs checked below. See references/seal_gloss_search_certificate.md.
PAD = 2.0 ** -29


def _fixed_layout(a, dims):
    if a.dtype != np.float32 or a.shape[-1] != dims or not np.isfinite(a).all():
        raise ValueError("Expected finite float32 descriptors of the original width")
    if np.max(np.abs(a), initial=0) > 2:
        raise ValueError("Descriptor exceeds the certified magnitude range")


def _spatial_norms(fixed):
    # Eight orientation bins for each of 36 spatial cells, after occupancy.
    bins = fixed[..., 36:].reshape((*fixed.shape[:-1], 8, 36))
    return np.sqrt(np.einsum("...ij,...ij->...j", bins, bins, dtype=np.float64, optimize=False))


def order_independent_dot(row, query):
    """Sufficient dyadic certificate for every binary64 addition order.

    Each binary32 product is exactly representable in binary64. Express all
    nonzero products in the smallest common power-of-two unit. Every partial
    sum, under any ordering or grouping, fits exactly in 53 bits if even the
    sum of the unsigned integer coefficients does.
    """
    products = np.multiply(row, query, dtype=np.float64)
    terms = [abs(float(x)).as_integer_ratio() for x in products if x]
    if not terms:
        return True
    denominator = max(d for _, d in terms)
    total = sum(n * (denominator // d) for n, d in terms)
    return total <= 2**53


@dataclass
class GalleryResult:
    winners: dict
    scores: dict
    eligible: dict
    survivors: dict
    possible_heads: dict
    possible_glosses: dict
    dense_reason: str | None
    optical: np.ndarray | None


def _winners(values, allowed):
    indices = np.flatnonzero(allowed)
    if not len(indices):
        return np.empty(0, dtype=np.intp), None
    top = values[indices].max()
    return indices[values[indices] == top], float(top)


def _blank():
    return dict.fromkeys(("head", "gloss", "xu_id", "text", "ref", "visual_head", "score"))


class SealSearch:
    """Attach to an authenticated SealReader without modifying it or its gallery."""

    def __init__(self, reader):
        self.reader = reader
        _fixed_layout(reader.fixed, 324)
        _fixed_layout(reader.embeddings, 96)
        if np.signbit(reader.fixed).any():
            raise ValueError("Optical occupancy/orientation must be nonnegative")
        if reader.fixed.ndim != 2 or reader.embeddings.shape != (len(reader.rows), 96):
            raise ValueError("Invalid gallery descriptor shape")
        self.cell_norms = _spatial_norms(reader.fixed)
        self.occupancy = np.ascontiguousarray(reader.fixed[:, :36])

    def search(self, fixed, embedding, allowed, *, strict=True, optical_control=False):
        """Return all native top ties in both scopes and optional full optical scores.

        Strict mode also certifies the bits of the reported native score.
        Compact mode uses the same reduced-row einsum and guards ambiguous ranks.
        """
        _fixed_layout(fixed, 324)
        _fixed_layout(embedding, 96)
        if fixed.shape != (324,) or embedding.shape != (96,) or np.signbit(fixed).any():
            raise ValueError("Invalid normalized query")
        r = self.reader
        if allowed.dtype != bool or allowed.shape != (len(r.rows),):
            raise ValueError("Expected a gallery-sized Boolean eligibility mask")
        scopes = {"open": allowed, "closed": allowed & r.closed}
        learned = dots(r.embeddings, embedding)
        partial = (learned + dots(self.occupancy, fixed[:36])) * 0.5
        upper = partial + 0.5 * dots(self.cell_norms, _spatial_norms(fixed)) + PAD
        keys = {}
        for scope, mask in scopes.items():
            pool = np.flatnonzero(mask)
            if len(pool):
                keys[scope] = pool[upper[pool].argmax()]
        seeds = np.array(sorted(set(keys.values())), dtype=np.intp)
        seed_scores = (dots(r.fixed[seeds], fixed) + learned[seeds]) * 0.5
        seed_lower = dict(zip(seeds, seed_scores - PAD, strict=True))
        survivors = {
            scope: mask & (upper >= seed_lower[keys[scope]]) if scope in keys else mask
            for scope, mask in scopes.items()
        }
        idx = np.flatnonzero(survivors["open"] | survivors["closed"])
        compact = np.full(len(r.rows), -np.inf)
        compact[idx] = 0.5 * (dots(r.fixed[idx], fixed) + learned[idx])
        scores, winners, heads, glosses = {}, {}, {}, {}
        reason = "optical_control" if optical_control else None
        for scope, mask in survivors.items():
            best, score = _winners(compact, mask)
            winners[scope], scores[scope] = best, score
            if score is None:
                heads[scope], glosses[scope] = (), ()
                continue
            # Each compact score is within PAD of the corresponding dense score.
            # Use actual key order to rule out a later candidate at an endpoint.
            addresses = np.flatnonzero(mask)
            low = compact[addresses] - PAD
            high = compact[addresses] + PAD
            earlier_lower = np.maximum.accumulate(np.r_[-np.inf, low[:-1]])
            possible = addresses[(high >= low.max()) & (high > earlier_lower)]
            h = {r.rows[i]["head"] for i in possible}
            heads[scope] = tuple(sorted(h))
            glosses[scope] = tuple(sorted({r.entries[v]["gloss"] for v in h}))
            if not reason and np.count_nonzero(high >= low.max()) > 1:
                reason = "overlapping_scores"
            elif not reason and strict and not order_independent_dot(r.fixed[best[0]], fixed):
                reason = "unrounded_score"
        optical = None
        if reason:
            optical = dots(r.fixed, fixed)
            dense = (optical + learned) * 0.5
            for scope, mask in survivors.items():
                winners[scope], scores[scope] = _winners(dense, mask)
        return GalleryResult(winners, scores, {k: int(v.sum()) for k, v in scopes.items()},
                             {k: int(v.sum()) for k, v in survivors.items()},
                             heads, glosses, reason, optical)

    def read(self, image):
        """Complete native record, including the full-gallery optical and pixel controls."""
        r = self.reader
        mask = canonical(image)
        if not mask.any():
            return r.read(image)
        allow = r.hashes != sha256(mask.tobytes()).hexdigest()
        fixed, embedding = r.query_vectors(mask)
        result = self.search(fixed, embedding, allow, optical_control=True)
        overlap = r.popcounts[np.bitwise_and(r.bits, np.packbits(mask))].sum(axis=1, dtype=np.int32)
        pixel = overlap / np.sqrt(np.maximum(1, r.pixel_counts.astype(np.float64) * int(mask.sum())))
        arms = {"frequency": r.record(r.frequency)}
        for scope, eligible in (("open", allow), ("closed", allow & r.closed)):
            if not eligible.any():
                arms.update({f"{scope}_{name}": _blank() for name in ("learned", "optical", "pixel", "shuffled")})
                continue
            i = int(result.winners[scope][0])
            head = r.rows[i]["head"]
            arms[scope + "_learned"] = r.record(head, i, result.scores[scope])
            arms[scope + "_shuffled"] = r.record(r.rotations[scope][head], i, result.scores[scope])
            for name, values in (("optical", result.optical), ("pixel", pixel)):
                a, val = _winners(values, eligible)
                j = int(a[0])
                arms[scope + "_" + name] = r.record(r.rows[j]["head"], j, val)
        return dict(status="read", excluded=int((~allow).sum()), arms=arms)
