"""Write a PNG continuation from a typed prefix or a row-major grid of 32-pixel print cells."""

import argparse
from pathlib import Path
import numpy as np
import torch
from ilm.visual_lm.optical_field import FieldWriter
from ilm.visual_lm.portable_writer import DEFAULT_FONT, read_image, read_text, save_grid


def pictured_prefix(alphabet, cells):
    pilcrow = bytes(read_text("¶", DEFAULT_FONT)[0])
    table = {**alphabet.by_ink, pilcrow: 0}
    try:
        return np.fromiter((table[bytes(x)] for x in cells), np.int64, count=len(cells))
    except KeyError as err:
        raise ValueError(
            "Unrecognised ink; use aligned cells in the supplied font"
        ) from err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--text")
    parser.add_argument(
        "--cells", type=int, help="Number of occupied cells in a padded input grid"
    )
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument(
        "--arm", choices=("long", "short", "counts", "all_counts"), default="long"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Zero selects greedy output; one samples from the learned distribution",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.cells is not None and args.image is None:
        parser.error("--cells applies to image input")
    if not 1 <= args.limit <= 4096:
        parser.error("--limit must be between 1 and 4096")
    torch.set_num_threads(2)
    writer = FieldWriter(args.arm)
    cells = (
        read_image(args.image, args.cells)
        if args.image
        else read_text(args.text.replace("\n", "¶"), DEFAULT_FONT)
    )
    seq = pictured_prefix(writer.alphabet, cells)
    out, n = writer.generate([seq], args.limit, args.temperature, args.seed)
    save_grid(writer.alphabet.cells[out[0, : n[0]]].tobytes(), args.output)
    print(f"Wrote {n[0]} cells. Paragraph stop: {n[0]<args.limit}.")


if __name__ == "__main__":
    main()
