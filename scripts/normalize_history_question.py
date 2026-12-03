"""Normalize the typeface of an aligned question strip for the historical writer."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ilm.visual_lm.dictionary_stream import read_strip, strip
from ilm.visual_lm.prompt_face import PromptFaceNormalizer


def main():
    default = Path(__file__).resolve().parents[1] / "models/page_inventory/pictured_cues.npz"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", type=Path, help="32-pixel-high grayscale question strip")
    parser.add_argument("output", type=Path, help="New normalized PNG for the writer's --question")
    parser.add_argument("--cue-bank", type=Path, default=default)
    args = parser.parse_args()
    with np.load(args.cue_bank, allow_pickle=False) as data, threadpool_limits(1):
        normalized = PromptFaceNormalizer(data["glyphs"])(read_strip(args.question))
    with args.output.open("xb") as out:
        strip(normalized).save(out, format="PNG")


if __name__ == "__main__":
    main()
