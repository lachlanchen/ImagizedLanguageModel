"""Resolve a native translation strip to FIT glyph images with the fixed Duan descriptor."""

import argparse
import gzip
from pathlib import Path

import torch

from ilm.eye import Eye
from scripts.write_duan_cross_font import BLOCK, cells
from scripts import write_visual_usage as native
from scripts.etym import visual_translation_partition as data

BANK = native.ROOT / "models/visual_translation_writer/genuine/ink.bin.gz"
BANK_SHA = "0300836126ce456e53dc1e50202f35ab8bde430fd16ec7513d941107eba8a33e"


class StripResolver:
    def __init__(self, tiles):
        self.keys = [data.corpus.digest(b) for b in tiles]
        if (
            not self.keys
            or self.keys != sorted(set(self.keys))
            or any(len(b) != 1024 for b in tiles)
        ):
            raise ValueError("Expected distinct SHA-ordered 32×32 FIT tiles")
        self.bank = dict(zip(self.keys, tiles, strict=True))
        self.eye = Eye()
        self.descriptors = self.eye.describe(cells(tiles), chunk=BLOCK)
        self.matches = {}

    @classmethod
    def load(cls):
        data.require(data.H(BANK) == BANK_SHA, "Wrong fitted translation ink")
        with gzip.open(BANK, "rb") as stream:
            return cls(list(iter(lambda: stream.read(1024), b"")))

    @torch.inference_mode()
    def map_tiles(self, palette):
        missing = sorted(palette.keys() - self.matches.keys())
        for start in range(0, len(missing), BLOCK):
            keys = missing[start : start + BLOCK]
            blobs = [palette[k] for k in keys]
            data.require(
                all(
                    len(b) == 1024 and data.corpus.digest(b) == k
                    for k, b in zip(keys, blobs, strict=True)
                ),
                "Bad input tile",
            )
            padded = blobs + [blobs[-1]] * (BLOCK - len(blobs))
            scores = self.eye.describe(cells(padded)) @ self.descriptors.T
            indices = scores.argmax(dim=1)
            maxima = scores.gather(1, indices[:, None])
            ties = (scores == maxima).sum(dim=1)
            for i, k in enumerate(keys):
                self.matches[k] = (self.keys[int(indices[i])], int(ties[i]))
        return {k: self.matches[k] for k in palette}

    def resolve(self, raw):
        keys, ink = native.native(raw)
        matches = self.map_tiles(ink)
        return data.png([matches[k][0] for k in keys], self.bank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.write_bytes(StripResolver.load().resolve(args.source.read_bytes()))
