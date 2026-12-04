"""Recover a derivational evidence page from its pictured headword."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from ilm import derivative_ink as ink
from ilm.derivative_head_reader import Reader, read_base_sense


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image", type=Path, help="A trimmed, single-row primary-atlas head PNG"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("program", "nearest"), default="program")
    parser.add_argument(
        "--writer",
        choices=("masked", "edit", "nearest"),
        help="Also generate a definition from the recovered page",
    )
    parser.add_argument(
        "--weights", type=Path, help="Original weights with the sibling fit.json"
    )
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("Choose an empty or new output directory")
    source = args.image.read_bytes()
    reader = Reader.load(args.weights) if args.weights else Reader.load()
    result = reader.predict(source, args.arm)
    files = {"head.png": source}
    trace = dict(
        analysis=result,
        base_sense=None,
        page_status="analysis_abstained",
        writer=args.writer,
    )
    if result["status"] == "ok":
        sense = read_base_sense(result["base"])
        if sense is None:
            trace["page_status"] = "base_sense_unavailable"
        else:
            gloss, address = sense
            trace.update(page_status="ok", base_sense=dict(text=gloss, address=address))
            page = ink.source(result["head"], result["base"], result["affix"], gloss)
            files["page.png"] = page
            if args.writer:
                from scripts.define_derivative import generate

                record, unit = generate(page, args.writer)
                files["answer.png"] = record.pop("png")
                readback = ink.read_answer(files["answer.png"])
                if record.get("text", readback) != readback:
                    raise ValueError("Writer text differs from native answer")
                trace["definition"] = dict(
                    text=readback, length_unit=unit, record=record
                )
    trace["files"] = {name: sha256(data).hexdigest() for name, data in files.items()}
    files["analysis.json"] = (
        json.dumps(trace, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.out_dir / name).write_bytes(data)
    print(json.dumps(trace, ensure_ascii=False))


if __name__ == "__main__":
    main()
