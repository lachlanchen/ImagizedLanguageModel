"""Compare two supplied Shuowen clauses on two real seal images."""

import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from ilm.seal_radical_choice import CandidateScorer, assignment
from ilm.seal_radical_posterior import Eye


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs=2, type=Path)
    parser.add_argument("--gloss", action="append", required=True)
    args = parser.parse_args()
    if len(args.gloss) != 2 or len(set(args.gloss)) != 2:
        parser.error("Supply two distinct --gloss values")
    model = CandidateScorer.load()
    eye = Eye.load()
    matrix = []
    for path in args.images:
        reading = eye.predict(path.read_bytes())
        if reading["nearest_id"] is None:
            parser.error(f"No usable ink in {path}")
        q = [reading["radicals"][r] for r in model.radicals]
        matrix.append([model.mass(q, g) for g in args.gloss])
    result = assignment(matrix)
    names = {1: "first image with first wording", -1: "first image with second wording", 0: "tie"}
    print(json.dumps(dict(assignment=names[result["decision"]], glosses=args.gloss, probabilities=matrix,
                          intact_fraction=result["intact_fraction"]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
