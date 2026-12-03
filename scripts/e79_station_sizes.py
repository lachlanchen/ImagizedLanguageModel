"""Measure real E79 array shapes at station scale, without reading or fitting production data."""

import argparse
import gc
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30


def measure(tokens):
    import numpy as np
    import e79_learner_over_like_text as core

    # State array dimensions depend on the repertoire size and recipe, not token frequencies.
    ids = np.tile(np.arange(6400, dtype=np.int32), 2)
    points = sorted(
        {1 << i for i in range(20, 29) if 1 << i < tokens} | {50_000_000, tokens}
    )
    sizes = {}
    for recipe in ("e76", "e77", "e76s", "e78"):
        sizes[recipe] = {}
        for bits in (24, 25):
            m, _ = core.build(ids, 6400, 201, bits, recipe, 256, 18)
            state = core.state_bytes(m)
            kept = sum(getattr(m, k).nbytes for k in core.KEPT)
            stream = 8 * (tokens + 2 * 65536)
            # The core's printed prediction and the external machine headroom are distinct.
            sizes[recipe][bits] = dict(
                state_bytes=state,
                kept_context_bytes=kept,
                stream_bytes=stream,
                core_formula_bytes=state + kept + stream + (1 << 29),
                checkpoint_and_trace_bytes=state * (len(points) + 2) + 4 * tokens,
            )
            del m
            gc.collect()
    return dict(
        training_token_planning_assumption=tokens,
        points=points,
        method="Real Mixer array nbytes with 6400 signs and the full registered layout. Input is two synthetic cycles through the vocabulary; no learner updates. Reset changes no array shape. Disk includes all registered snapshots plus two temporary states and the first-sight trace, before filesystem/headroom allowances. Production admission uses actual B and A and both actual core CLI admits.",
        arrays=sizes,
        code_sha256={
            p: core.file_digest(ROOT / p)
            for p in ("scripts/e79_learner_over_like_text.py", "ilm/mixer.py")
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, required=True)
    args = ap.parse_args()
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    print(json.dumps(measure(args.tokens), indent=2))
