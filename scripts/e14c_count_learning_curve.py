"""E14c (references/counts_cache_induction_protocol.md, addendum): the count
memory's learning curve. Modified Kneser-Ney memories built from the first
2^k symbols of the training stream, scored on the same test targets with the
same within-window context as E11, with each build's CPU-seconds.
Usage: python3 scripts/e14c_count_learning_curve.py zh|cuneiform
Writes references/evidence/e14/{script}_learning_curve.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402

SIZES = {"zh": range(18, 24), "cuneiform": range(17, 23)}


def main(script):
    D = e14.DIRS[script]
    out = e14.EVID / f"{script}_learning_curve.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    train, dev, test = (np.load(D / f"{k}.npy") for k in ("train", "dev", "test"))
    n_omega = len(np.load(D / "counts.npy"))
    Wd, Wt = e14.windows(dev), e14.windows(test)
    rows = []
    for k in SIZES[script]:
        n = 2 ** k
        c0 = time.process_time()
        mem = RunMemory.build([train[:n].astype(np.int64) + 2], n_omega + 2).modified_kn(prune_orders=())
        cpu = time.process_time() - c0
        pd, pt = e14.kn_target_probs(mem, Wd), e14.kn_target_probs(mem, Wt)
        eps = min(e14.EPS, key=lambda e: -np.log2((1 - e) * pd + e / n_omega).mean())
        bits = float(-np.log2((1 - eps) * pt + eps / n_omega).mean())
        rows.append(dict(log2_training_symbols=k, training_symbols=n, build_cpu_seconds=round(cpu, 3), eps=eps,
                         test_bits=bits, memory_bytes=mem.model_nbytes()))
        print(json.dumps(rows[-1]), flush=True)
    out.write_text(json.dumps(dict(protocol="references/counts_cache_induction_protocol.md (addendum E14c)", script=script, curve=rows), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
