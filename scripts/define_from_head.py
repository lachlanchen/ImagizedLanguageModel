"""Build a definition evidence page from a single native headword PNG."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from ilm import derivative_ink as ink
from ilm.derivative_base_sense import read_base_sense
from ilm.pictured_head_analysis import JointReader
from scripts.define_derivative import generate

MODELS = Path(__file__).resolve().parents[1] / "models"


def writer_assets(mode):
    if mode == "masked":
        return MODELS / "derivative_mask_writer", (
            "fit.json",
            "writer.safetensors",
            "optics.npy",
            "words.json.gz",
        )
    return MODELS / "derivational_definition_baseline", ("fit.json", "model.json.gz")


def publish(source, analysis, writer=None):
    files = {"head.png": source}
    trace = dict(
        analysis=analysis,
        base_sense=None,
        page_status="analysis_abstained",
        writer=writer,
        writer_status="no_page" if writer else "not_requested",
    )
    if analysis["status"] == "ok":
        base = analysis["base"]
        if not base or not analysis["affix"] or base == analysis["head"]:
            raise ValueError(
                "Complete analysis requires a distinct base and a signed affix"
            )
        sense = read_base_sense(base)
        if sense is None:
            trace["page_status"] = "base_sense_unavailable"
        else:
            text, address = sense
            files["page.png"] = ink.source(
                analysis["head"], base, analysis["affix"], text
            )
            trace.update(page_status="ok", base_sense=dict(text=text, address=address))
    if writer and "page.png" in files:
        folder, required = writer_assets(writer)
        missing = [name for name in required if not (folder / name).is_file()]
        if missing:
            trace.update(
                writer_status="weights_unavailable", missing_writer_files=missing
            )
        else:
            record, unit = generate(files["page.png"], writer, folder)
            answer = record.pop("png")
            wording = ink.read_answer(answer)
            if record.get("text", wording) != wording:
                raise ValueError("Definition writer text differs from emitted ink")
            files["answer.png"] = answer
            trace.update(
                writer_status="written",
                definition=dict(text=wording, length_unit=unit, record=record),
            )
    trace["files"] = {name: sha256(raw).hexdigest() for name, raw in files.items()}
    return files, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path, help="One native headword strip")
    p.add_argument(
        "--arm", choices=("joint", "literal", "program", "nearest"), default="joint"
    )
    p.add_argument(
        "--writer",
        choices=("masked", "edit", "nearest"),
        help="Use the installed four-field writer on the reconstructed page",
    )
    p.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        p.error("Choose an empty or new output directory")
    source = args.image.read_bytes()
    if args.arm in ("joint", "literal"):
        reader = JointReader.load()
    else:
        from ilm.derivative_head_reader import Reader

        reader = Reader.load()
    files, trace = publish(source, reader.predict(source, args.arm), args.writer)
    output = json.dumps(trace, ensure_ascii=False, indent=2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        (args.out_dir / name).write_bytes(raw)
    (args.out_dir / "analysis.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
