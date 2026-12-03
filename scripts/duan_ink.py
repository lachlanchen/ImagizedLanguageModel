"""Encode or restore one 32 × 32 grayscale glyph, without text or font lookup."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ilm.spatial_ink import SIDE, SpatialInk

STATE = Path(__file__).resolve().parents[1] / "models/duan_spatial_ink/frequencies.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("encode", "decode"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--model", type=Path, default=STATE)
    args = parser.parse_args()
    try:
        with np.load(args.model, allow_pickle=False) as archive:
            model = SpatialInk(archive["frequencies"])
        if args.operation == "encode":
            with Image.open(args.source) as image:
                if image.mode != "L" or image.size != (SIDE, SIDE):
                    raise ValueError("Supply one 32 × 32 grayscale glyph image")
                ink = (255 - np.asarray(image)).tobytes()
            args.destination.write_bytes(model.encode(ink))
        else:
            ink = np.frombuffer(model.decode(args.source.read_bytes()), dtype=np.uint8)
            Image.fromarray(255 - ink.reshape(SIDE, SIDE)).save(
                args.destination, format="PNG"
            )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
