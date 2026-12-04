"""Infer a single pictured opening from an original seal crop."""

import argparse
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from ilm.compact_seal_writer import OpeningReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", choices=("compact", "original", "exhaustive"), default="compact")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    answer, png = OpeningReader.load(args.backend).read(args.image.read_bytes())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if png is not None:
        (args.out_dir / "answer.png").write_bytes(png)
    elif (args.out_dir / "answer.png").exists():
        raise FileExistsError("Use a new output directory")
    value = json.dumps(answer, ensure_ascii=False, indent=2) + "\n"
    (args.out_dir / "answer.json").write_text(value)
    print(value, end="")


if __name__ == "__main__":
    main()
