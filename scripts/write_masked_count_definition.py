"""Write a pictured English definition by filling a fixed-length word canvas."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ilm.masked_count_definition import Model, MODES

FIT = Path(__file__).resolve().parents[1] / "models/masked_count_definition"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--mode", choices=MODES, default="infill")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        parser.error("Choose an empty or new output directory")
    raw = args.image.read_bytes()
    start = perf_counter()
    model = Model.load(FIT)
    loaded = perf_counter()
    answer = model.predict(raw, args.mode)
    seconds = perf_counter() - loaded
    png = answer.pop("png")
    receipt = dict(**answer, mode=args.mode, image_sha256=sha256(raw).hexdigest(),
                   answer_sha256=sha256(png).hexdigest(), restore_seconds=loaded-start, predict_seconds=seconds)
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as directory:
        folder = Path(directory) / "result"
        folder.mkdir()
        (folder/"answer.png").write_bytes(png)
        (folder/"answer.json").write_text(json.dumps(receipt, indent=2)+"\n")
        folder.rename(args.out_dir)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
