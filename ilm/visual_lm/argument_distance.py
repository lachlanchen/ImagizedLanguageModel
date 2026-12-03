"""Compare estimated event arguments by their written form across page layouts."""

from collections import defaultdict
from math import fsum, isclose, isfinite


def pooled_argument(words, probabilities):
    if len(probabilities) != len(words) + 1:
        raise ValueError("Expected word positions followed by the absent outcome")
    masses = defaultdict(list)
    for ink, p in zip((*words, None), probabilities, strict=True):
        p = float(p)
        if not isfinite(p) or p < 0:
            raise ValueError("Invalid mass")
        masses[ink].append(p)
    if not isclose(fsum(float(v) for v in probabilities), 1.0, abs_tol=1e-6):
        raise ValueError("Unnormalized argument posterior")
    return {key: fsum(parts) for key, parts in masses.items()}


def variation(left, right):
    return 0.5 * fsum(
        abs(left.get(w, 0.0) - right.get(w, 0.0)) for w in left.keys() | right.keys()
    )


def compare_endpoints(left, right, left_gold, right_gold):
    """Check the Lean bounds when independently supplied correct endpoints are available."""
    distance = variation(left, right)
    p, q = left[left_gold], right[right_gold]
    same = left_gold == right_gold
    low, high = (0.0, 1 - min(p, q)) if same else (max(0.0, p + q - 1), 1.0)
    if not low - 1e-6 <= distance <= high + 1e-6:
        raise ArithmeticError("Role change violates the registered posterior bounds")
    return dict(
        same_endpoint=same,
        left_gold_mass=p,
        right_gold_mass=q,
        variation=distance,
        lower_bound=low,
        upper_bound=high,
    )
