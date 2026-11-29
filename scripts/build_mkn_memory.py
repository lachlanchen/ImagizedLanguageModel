"""E9 (references/ptlm_modified_kn_protocol.md): modified Kneser-Ney discounts,
estimated from the frozen full memory's count-of-counts, with the E6 cutoff."""

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402

WORK = ROOT / "data/ptlm"
EVID = ROOT / "references/evidence/ptlm_v3m"


def main():
    t0 = time.time()
    full = RunMemory.load(WORK / "memory.npz")
    m = full.modified_kn(prune_orders=(4, 3))
    seconds = time.time() - t0
    m.save(WORK / "memory_mkn.npz")
    EVID.mkdir(parents=True, exist_ok=True)
    rec = dict(protocol="references/ptlm_modified_kn_protocol.md", seconds=round(seconds, 1),
               discounts={str(k): v for k, v in m.discounts.items()},
               model_bytes=m.model_nbytes(), model_bytes_full=full.model_nbytes(),
               sha256=hashlib.sha256((WORK / "memory_mkn.npz").read_bytes()).hexdigest())
    (EVID / "memory.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
