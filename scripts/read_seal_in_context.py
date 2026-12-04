"""Read a photographed Chinese seal alongside a pictured usage with its head masked."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from PIL import Image

from ilm.seal_gloss_ink import Ink


def candidate_cells(png, final_key):
    """Recover physical body keys from a strip with the final 也 cell present."""
    with Image.open(BytesIO(png)) as im:
        if im.height != 32 or im.width % 32 or im.width < 64:
            raise ValueError("Supply the body and final 也 in grayscale 32px cells")
        gray = im.convert("L")
        invert = bytes(range(255, -1, -1))
        keys = []
        for x in range(0, gray.width, 32):
            tile = gray.crop((x, 0, x+32, 32)).tobytes().translate(invert)
            keys.append(sha256(tile).hexdigest())
    if keys[-1] != final_key:
        raise ValueError("The supplied strip must end with the native 也")
    return keys[:-1]


def main():
    from ilm.shuowen_context_reader import Model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head_jpeg", type=Path)
    parser.add_argument("masked_quote_png", type=Path)
    parser.add_argument("--mode", choices=("ordered", "bag", "image", "context"), default="ordered")
    parser.add_argument("--candidate-png", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    jpg, quote = args.head_jpeg.read_bytes(), args.masked_quote_png.read_bytes()
    model = Model.load()
    state = model.features(jpg, quote, mode=args.mode)
    record = dict(model.free(state))
    raw = record.pop("png")
    record.update(mode=args.mode, source=sha256(jpg).hexdigest(), context=sha256(quote).hexdigest(),
                  png=sha256(raw).hexdigest(), state=state)
    if args.candidate_png:
        end = Ink.load().keys["也"]
        record["candidates"] = []
        for path in args.candidate_png:
            blob = path.read_bytes()
            bits = model.score(state, candidate_cells(blob, end))
            record["candidates"].append(dict(png=sha256(blob).hexdigest(), bits=bits))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "answer.png").write_bytes(raw)
    (args.out_dir / "answer.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k:v for k,v in record.items() if k != "state"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
