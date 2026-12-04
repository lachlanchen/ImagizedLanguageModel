"""Translate one native Egyptian sign strip into a German PNG and witnessed phrase trace."""

import argparse
import json
from pathlib import Path

from ilm.tla_phrase_writer import MODES, PhraseWriter, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/tla_phrase_writer")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="context")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    runtime = PhraseWriter.load(args.model, modes=(args.mode,))
    result = runtime.predict(args.source.read_bytes(), args.mode)
    args.output.write_bytes(result.pop("png"))
    args.trace.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
