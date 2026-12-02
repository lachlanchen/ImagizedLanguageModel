"""Write a stopped answer to a pictured question about a row-aligned lexical page."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file
from ilm.visual_lm.dictionary_stream import read_strip, strip
from ilm.visual_lm.lexical_clause import LexicalClauseWriter, STOP

DEFAULT = (
    Path(__file__).resolve().parents[1] / "models/lexical_clause/localized.safetensors"
)
KEY_CELLS = 20


def load(path=DEFAULT):
    state = load_file(str(path))
    model = LexicalClauseWriter(state["atlas"])
    model.load_state_dict(state)
    return model.eval()


def pack_page(heading, keys, values):
    if len(keys) != len(values) or not keys or max(map(len, keys)) > KEY_CELLS:
        raise ValueError("Each key needs one value and must fit the key column")
    width = max(len(heading), KEY_CELLS + max(map(len, values)))
    rows = np.zeros((len(keys) + 1, width, 32, 32), np.uint8)
    rows[0, : len(heading)] = heading
    for i, (k, v) in enumerate(zip(keys, values), 1):
        rows[i, : len(k)] = k
        rows[i, KEY_CELLS : KEY_CELLS + len(v)] = v
    return Image.fromarray(
        255 - rows.transpose(0, 2, 1, 3).reshape(len(rows) * 32, width * 32)
    )


def read_page(path):
    with Image.open(path) as f:
        pixels = 255 - np.asarray(f.convert("L"))
    h, w = pixels.shape
    if h % 32 or w % 32 or h < 64 or w // 32 <= KEY_CELLS:
        raise ValueError(
            "Expected a 32-pixel grid, heading and two-column evidence rows"
        )
    rows = pixels.reshape(h // 32, 32, w // 32, 32).transpose(0, 2, 1, 3)

    def trim(cells):
        ink = np.flatnonzero(cells.any(axis=(1, 2)))
        if not len(ink):
            raise ValueError("Empty heading, evidence key or evidence value")
        return cells[: ink[-1] + 1].copy()

    return (
        trim(rows[0]),
        [trim(row[:KEY_CELLS]) for row in rows[1:]],
        [trim(row[KEY_CELLS:]) for row in rows[1:]],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("page", "question", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--weights", type=Path, default=DEFAULT)
    args = p.parse_args()
    torch.set_num_threads(2)
    head, keys, values = read_page(args.page)
    result, row, actions = load(args.weights).answer(
        head, read_strip(args.question), keys, values
    )
    if not len(result):
        raise SystemExit("Model produced an empty answer")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    strip(result).save(args.output)
    print(f"row={row+1} cells={len(result)} stopped={actions[-1]==STOP}")


if __name__ == "__main__":
    main()
