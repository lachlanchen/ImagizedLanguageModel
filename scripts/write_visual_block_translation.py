"""Translate one native Chinese PNG using the frozen joint English block motor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ilm.visual_lm.ordered_block_translation import BlockTranslator
from scripts.write_visual_usage import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=Path, default=ROOT / "models/visual_block_translation"
    )
    for name in ("source", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--trace", type=Path)
    p.add_argument("--blocks", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = BlockTranslator.load(args.model).generate(args.source.read_bytes())
    args.output.write_bytes(result.pop("png"))
    blocks = result.pop("blocks")
    if args.blocks:
        np.save(args.blocks, blocks, allow_pickle=False)
    result["block_count"] = len(blocks)
    trace = json.dumps(result) + "\n"
    if args.trace:
        args.trace.write_text(trace)
    print(trace, end="")


if __name__ == "__main__":
    main()
