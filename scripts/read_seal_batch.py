"""Return one Shuowen lexical JSON record per cropped image in argument order."""

import argparse
import json
import os
from pathlib import Path


def load_reader(backend, directory):
    if backend == "numpy":
        from ilm.seal_gloss_numpy import NumpySealReader

        return NumpySealReader.load(directory)
    if backend == "torch":
        import torch
        from ilm.seal_lexical_lookup import LexicalLookup

        torch.set_num_threads(1)
        return LexicalLookup.load(directory)
    raise ValueError(f"Unknown backend: {backend}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/seal_gloss_reader",
    )
    args = parser.parse_args()
    for setting in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[setting] = "1"
    reader = load_reader(args.backend, args.model)
    for image in args.images:
        print(
            json.dumps(
                reader.read(image.read_bytes()), ensure_ascii=False, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
