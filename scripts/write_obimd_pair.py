"""Restore two adjacent OBIMD signs from their pictured context on CPU."""

import argparse
import json
from pathlib import Path

import torch
from ilm.visual_lm.obimd_pair_writer import MODES, PairWriter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/obimd_pair_writer",
    )
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--mask", required=True, type=int)
    ap.add_argument("--mode", choices=MODES, default="learned")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--trace", type=Path)
    opts = ap.parse_args()
    torch.set_num_threads(1)
    result = PairWriter.load(opts.model).predict(
        opts.source.read_bytes(), opts.mask, opts.mode
    )
    opts.output.write_bytes(result.pop("png"))
    text = json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2)
    if opts.trace:
        opts.trace.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
