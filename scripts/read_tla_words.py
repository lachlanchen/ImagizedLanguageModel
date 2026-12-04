"""Read the ordered word analyses of a native Egyptian sign strip."""

import argparse
import json
from pathlib import Path

from ilm.tla_contextual_reader import MODES, Reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("models/tla_contextual_reader")
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--mode", choices=MODES, default="context")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = Reader.load(args.model).predict(args.source.read_bytes(), args.mode)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
