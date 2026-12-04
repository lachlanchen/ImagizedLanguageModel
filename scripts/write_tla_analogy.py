"""Write a complete German translation from a native pictured Egyptian sentence."""

import argparse
from pathlib import Path
import json
from ilm.visual_lm.tla_analogical_writer import EgyptianWriter, MODES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/tla_analogical_writer",
    )
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--mode", choices=MODES, default="edited")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--base-output", type=Path)
    ap.add_argument("--trace", type=Path)
    args = ap.parse_args()
    files = [
        p.resolve()
        for p in (args.source, args.output, args.base_output, args.trace)
        if p is not None
    ]
    if len(set(files)) != len(files):
        ap.error("Use a separate path for each image and trace")
    writer = EgyptianWriter.load(args.model)
    result = writer.predict(args.source.read_bytes(), args.mode)
    args.output.write_bytes(result.pop("png"))
    base = result.pop("base_png")
    if args.base_output:
        args.base_output.write_bytes(base)
    if args.trace:
        args.trace.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    print(result["mode"], result["status"], result["length"], result["stop"])


if __name__ == "__main__":
    main()
