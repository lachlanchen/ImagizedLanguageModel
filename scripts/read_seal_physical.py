"""Write one Shuowen opening or score supplied native openings under a lossless tile prior."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from PIL import Image

from ilm.seal_gloss_ink import NEGATIVE
from ilm.shuowen_physical_escape import Model


def body_tiles(blob, suffix):
    with Image.open(BytesIO(blob)) as image:
        if (image.format != "PNG" or image.mode != "L" or image.height != 32
                or image.width < 64 or image.width % 32):
            raise ValueError("Supply a native grayscale strip with a body and the final 也")
        tiles = [image.crop((x, 0, x+32, 32)).tobytes().translate(NEGATIVE)
                 for x in range(0, image.width, 32)]
    if tiles.pop() != suffix:
        raise ValueError("The final tile must be the native 也")
    return tiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head_jpeg", type=Path)
    parser.add_argument("masked_quote_png", type=Path)
    parser.add_argument("--mode", choices=("ordered","bag","image","context"), default="ordered")
    parser.add_argument("--candidate-png", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    model = Model.load()
    head, quote = args.head_jpeg.read_bytes(), args.masked_quote_png.read_bytes()
    state = model.original.features(head, quote, args.mode)
    answer = model.free(state)
    png = answer.pop("png")
    ink = model.original.ink
    suffix = ink.palette[ink.keys["也"]]
    candidates = []
    for path in args.candidate_png:
        blob = path.read_bytes()
        detail = model.score_details(state, body_tiles(blob, suffix))
        candidates.append(dict(png=sha256(blob).hexdigest(), **detail))
    answer.update(state=state, mode=args.mode, source=sha256(head).hexdigest(), context=sha256(quote).hexdigest(),
                  png=sha256(png).hexdigest(), candidates=candidates)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir/"answer.png").write_bytes(png)
    (args.out_dir/"answer.json").write_text(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in answer.items() if k!="state"}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
