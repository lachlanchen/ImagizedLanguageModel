"""Write a complete native definition from a pictured derivative, base, affix and gloss."""

import argparse
import json
from pathlib import Path

from ilm.derivational_definition_baseline import Baseline, DEFAULT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--mode", choices=("nearest", "transfer"), default="transfer")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    record = Baseline.load(args.model).predict(args.image.read_bytes(), args.mode)
    args.output.write_bytes(record.pop("png"))
    text = json.dumps(record, ensure_ascii=False, indent=2)
    if args.trace:
        args.trace.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
