"""E6 (references/ptlm_memory_pruning_protocol.md): build the pruned count memory
from the frozen one and record its receipt."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402

WORK = ROOT / "data/ptlm"
EVID = ROOT / "references/evidence/ptlm_v3p"


def main():
    t0 = time.time()
    full = RunMemory.load(WORK / "memory.npz")
    pruned = full.pruned(min_count=2, orders=(4, 3))
    seconds = time.time() - t0
    pruned.save(WORK / "memory_pruned.npz")
    rec = dict(
        protocol="references/ptlm_memory_pruning_protocol.md", prune_seconds=round(seconds, 1),
        model_bytes_full=full.model_nbytes(), model_bytes_pruned=pruned.model_nbytes(),
        ratio=full.model_nbytes() / pruned.model_nbytes(),
        file_bytes_pruned=(WORK / "memory_pruned.npz").stat().st_size,
        tables={f"t{o}": dict(pairs_full=int(len(getattr(full, f"t{o}").count)), pairs_pruned=int(len(getattr(pruned, f"t{o}").count)),
                              contexts_full=int(len(getattr(full, f"t{o}").ctx)), contexts_pruned=int(len(getattr(pruned, f"t{o}").ctx)))
                for o in (4, 3, 2)},
        sha256=hashlib.sha256((WORK / "memory_pruned.npz").read_bytes()).hexdigest(),
    )
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "memory.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
