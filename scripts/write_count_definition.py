"""Write a definition from a pictured derivative, base, affix and base definition."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ilm import definition_count as language
from scripts.train_definition_count import FIT
from scripts.etym.affix_definition_data import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--mode", default="ordered", choices=language.MODES)
    args = p.parse_args()
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        p.error("Choose a new or empty answer directory")
    raw = args.image.read_bytes()
    start = perf_counter()
    model = language.Model.load(FIT, args.mode)
    loaded = perf_counter()
    answer = model.predict(raw)
    elapsed = perf_counter() - loaded
    pixels = answer.pop("png")
    result = dict(**answer, mode=args.mode, input_sha256=digest(raw), answer_sha256=digest(pixels),
                  load_seconds=loaded-start, predict_seconds=elapsed)
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        (stage / "answer.png").write_bytes(pixels)
        (stage / "answer.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(args.out_dir)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
