"""Bound recovery of earlier affines from the four trained visual blocks.

Run from the ILM checkout with the fitted child project as its sibling.
No reference answers, images, optimizer states or inference are needed.
"""

from __future__ import annotations
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
from math import isfinite

import numpy as np
from safetensors.numpy import load

SCALE = 1 << 149
ROOT = Path("references/evidence/ink_recall")
FITS = {
    "pretrain": "fc02972288c7ee77983c893c56577fa00903c213f0dadaf433b9e1a2926aa565",
    "shared": "c10c4639ba5bd2f03910b8a90ada2e2f0c7f6e8955cee298536d3d149923f332",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensors(root, key):
    tag = root / "evidence/stream-v1/glyph-context" / (key + ".json")
    assert digest(tag) == FITS[key]
    record = json.loads(tag.read_bytes())
    weights = root / ".local/stream-v1/glyph-context" / key / "weights.safetensors"
    blob = weights.read_bytes()
    assert sha256(blob).hexdigest() == record["weights"]
    return load(blob)


def integral(x):
    # Every finite float32 is an integer multiple of 2^-149.
    assert isfinite(x)
    u, v = x.as_integer_ratio()
    assert SCALE % v == 0
    return u * (SCALE // v)


def describe(x, y):
    """Exact integer normal equations and division brackets, per channel."""
    assert x.dtype == y.dtype == np.float32 and x.shape == y.shape and x.ndim == 2
    discrepancy = lo = hi = impossible = zero = 0
    for a, b in zip(x.tolist(), y.tolist(), strict=True):
        assert len(a) == len(b) == 512
        q = list(map(integral, a))
        p = list(map(integral, b))
        xx = sum(t * t for t in q)
        yy = sum(t * t for t in p)
        xy = sum(t * s for t, s in zip(q, p, strict=True))
        if xx == 0:
            assert xy == 0
            zero += 1
            impossible += int(yy > 0)
        else:
            gram = xx * yy - xy * xy
            assert gram >= 0
            impossible += int(gram > 0)
            # (xx - xy)^2 / xx is the decrease from gain one.
            drop, rem = divmod((xx - xy) ** 2, xx)
            lo += drop
            hi += drop + int(bool(rem))
        discrepancy += xx + yy - 2 * xy
    assert 0 <= lo <= hi <= discrepancy
    return dict(
        channels=len(x),
        weights=x.size,
        zero=zero,
        impossible=impossible,
        squared_change=discrepancy,
        saved_lower=lo,
        saved_upper=hi,
    )


def report(row):
    assert row["squared_change"] > 0
    q = 10**12
    low, high = (row[k] for k in ("saved_lower", "saved_upper"))
    d = row["squared_change"]
    return dict(**row, saved_share_trillionths=[q * low // d, (q * high + d - 1) // d])


def audit(root):
    nets = [tensors(root, k) for k in ("shared", "pretrain")]
    stats = {}
    for j in range(4):
        label = f"encoder.layers.{j}."
        for k, index in (("key", 1), ("value", 2)):
            rows = [np.split(x[label + "qkv.weight"], 3)[index] for x in nets]
            stats[f"{j}/{k}"] = describe(*rows)
        cols = [x[label + "contract.weight"].T for x in nets]
        stats[f"{j}/contract"] = describe(*cols)
    total = {k: sum(r[k] for r in stats.values()) for k in stats["0/key"]}
    assert total["channels"] == 9472 and total["weights"] == 9472 * 512
    return dict(
        proof=digest(Path("formal/ilm_theory/IlmTheory/InkRecall.lean")),
        axioms=digest(ROOT / "axioms.txt"),
        code=digest(Path(__file__)),
        checkpoints=FITS,
        squared_unit="2^-298",
        all=report(total),
        maps={k: report(v) for k, v in stats.items()},
    )


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, default=Path("../RadialSpacesLearning"))
    args.add_argument("--save", action="store_true")
    cfg = args.parse_args()
    if not __debug__:
        raise RuntimeError("Use assertions for the proof checks")
    result = audit(cfg.root)
    out = ROOT / "projection.json"
    if cfg.save:
        with out.open("x") as f:
            json.dump(result, f, sort_keys=True, indent=2)
            f.write("\n")
    assert json.loads(out.read_bytes()) == result
    print(result["all"], digest(out))


if __name__ == "__main__":
    main()
