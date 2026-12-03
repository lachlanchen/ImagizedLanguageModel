"""Quote a clause in its original ink using the frozen Duan reader and a train-only glyph bank."""

import argparse
import gzip
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ilm.eye import Eye
from ilm.visual_lm.duan_page import pack_reply, read_note, read_page, tile_key
from ilm.visual_lm.duan_reader import NoteExample, encode
from scripts.write_duan_commentary import MODEL, restore

PROTOTYPES = MODEL.parents[1] / "duan_cross_font/train_tiles.bin.gz"
BLOCK = 32


def cells(blobs):
    return np.frombuffer(b"".join(blobs), dtype=np.uint8).reshape(-1, 32, 32).copy()


class InkAdapter:
    """Names every observed cell by the closest unit descriptor in TRAIN ink order."""

    def __init__(self, tiles):
        self.eye = Eye()
        self.keys = tuple(tile_key(blob) for blob in tiles)
        if not self.keys or self.keys != tuple(sorted(set(self.keys))):
            raise ValueError(
                "Expected a nonempty bank of distinct tiles in digest order"
            )
        self.descriptors = self.eye.describe(cells(tiles), chunk=BLOCK)
        self.cache = {}

    @classmethod
    def load(cls, path=PROTOTYPES):
        with gzip.open(path, "rb") as f:
            return cls(list(iter(lambda: f.read(1024), b"")))

    def map_tiles(self, palette):
        missing = sorted(palette.keys() - self.cache.keys())
        for i in range(0, len(missing), BLOCK):
            keys = missing[i : i + BLOCK]
            blobs = [palette[key] for key in keys]
            if any(tile_key(blob) != key for key, blob in zip(keys, blobs)):
                raise ValueError("Glyph address differs from its ink")
            # Constant batch shape makes a CLI call on one note reproduce a banked call.
            padded = blobs + [blobs[-1]] * (BLOCK - len(blobs))
            descriptors = self.eye.describe(cells(padded))
            indices = (descriptors @ self.descriptors.T).argmax(dim=1).tolist()
            self.cache.update((key, self.keys[j]) for key, j in zip(keys, indices))
        return {key: self.cache[key] for key in palette}


@torch.inference_mode()
def score_image(model, page, note, adapter=None, lexical=False):
    clauses, page_ink = read_page(page)
    query, query_ink = read_note(note)
    if adapter is None:
        keys, runs = query, clauses
    else:
        mapping = adapter.map_tiles(page_ink | query_ink)
        keys = tuple(map(mapping.__getitem__, query))
        runs = [tuple(map(mapping.__getitem__, c)) for c in clauses]
    example = NoteExample.prepare(encode(keys), tuple(encode(c) for c in runs))
    logits = example.overlap.mean(axis=1) if lexical else model([example])[0].numpy()
    index = int(logits.argmax())
    return index, pack_reply(clauses[index], page_ink), logits.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("page", "note", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--prototypes", type=Path, default=PROTOTYPES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with Image.open(args.page) as page, Image.open(args.note) as note:
        if page.format != "PNG" or note.format != "PNG":
            parser.error("Expected two grayscale PNGs")
        index, reply, _ = score_image(
            restore(args.model), page, note, InkAdapter.load(args.prototypes)
        )
    reply.save(args.output, format="PNG")
    print(f"Selected clause {index+1}")


if __name__ == "__main__":
    main()
