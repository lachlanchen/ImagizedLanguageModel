"""Read a pictured Egyptian line with the exact indexed dictionary."""

import argparse
import json
from pathlib import Path

from ilm.tla_indexed_dictionary_reader import IndexedDictionaryReader
from scripts.read_tla_dictionary import ROOT, page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=ROOT / "models/tla_dictionary_reader"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.source, args.output, args.html) if p]
    if len(set(paths)) != len(paths):
        parser.error("Supply distinct source and output files")
    reader = IndexedDictionaryReader.load(args.model)
    raw = args.source.read_bytes()
    response = reader.predict(raw)
    if args.html:
        args.html.write_text(page(reader, raw, response), encoding="utf-8")
    for word in response["words"]:
        word["dictionary_entries"] = [
            reader.entries[i] for i in word["witness_indices"]
        ]
    args.output.write_text(
        json.dumps(response, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
