"""Match two photographed seals to two supplied Chinese opening strips."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from ilm.shuowen_context_reader import Model
from scripts.read_seal_in_context import candidate_cells


def compare(model, states, bodies):
    details = [[model.score_details(state, body) for body in bodies] for state in states]
    bits = [[d["bits"] for d in row] for row in details]
    margin = math.fsum([bits[0][1],bits[1][0],-bits[0][0],-bits[1][1]])
    decision = "tie" if abs(margin) <= 1e-10 else ("intact" if margin > 0 else "exchanged")
    return dict(bits=bits, exchanged_minus_intact_bits=margin, decision=decision), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs=2)
    parser.add_argument("--opening", type=Path, action="append", required=True)
    args = parser.parse_args()
    if len(args.opening) != 2:
        parser.error("Supply exactly two --opening PNG files")
    model = Model.load()
    pictures = [p.read_bytes() for p in args.images]
    candidates = [p.read_bytes() for p in args.opening]
    states = [model.features(p,None,mode="image") for p in pictures]
    if any(s["source_status"] != "ok" for s in states):
        parser.error("Each source photograph must contain usable ink")
    bodies = [candidate_cells(p,model.ink.keys["也"]) for p in candidates]
    result,_ = compare(model,states,bodies)
    result.update(source=[sha256(p).hexdigest() for p in pictures], opening=[sha256(p).hexdigest() for p in candidates])
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
