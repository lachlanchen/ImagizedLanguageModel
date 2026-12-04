"""Read native Egyptian words and write ranked, addressed edition analyses to JSON."""

import argparse
import json
from pathlib import Path

from ilm.tla_open_spelling import MODES, ROOT, OpenReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=ROOT / "models/tla_open_spelling_reader"
    )
    parser.add_argument("--mode", choices=MODES, default="ordered")
    args = parser.parse_args()
    reader = OpenReader.load(args.model)
    result = reader.predict(args.source.read_bytes(), args.mode)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
