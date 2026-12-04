"""Produce a native English definition from typed fields or a four-row image."""

import argparse
import json
from pathlib import Path

from ilm import derivative_ink as codec
from ilm import derivative_source_adapter as optics


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="An existing four-row native PNG")
    source.add_argument("--head", help="The derivative on row one")
    p.add_argument("--base")
    p.add_argument("--affix")
    p.add_argument("--base-gloss")
    p.add_argument(
        "--face", choices=codec.FONTS, help="Typeface for typed source fields"
    )
    p.add_argument(
        "--known-face",
        choices=codec.FONTS,
        help="Require exact input tiles in the named atlas",
    )
    p.add_argument("--mode", choices=("masked", "edit", "nearest"), default="masked")
    p.add_argument(
        "--model", type=Path, help="Checkpoint directory for the selected writer"
    )
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument(
        "--plan-only",
        action="store_true",
        help="Write sources and optical receipt without loading a model",
    )
    a = p.parse_args()
    if a.image is not None and any(
        x is not None for x in (a.base, a.affix, a.base_gloss, a.face)
    ):
        p.error("--image takes no typed source fields or rendering face")
    if a.head is not None and any(x is None for x in (a.base, a.affix, a.base_gloss)):
        p.error("--head requires --base, --affix and --base-gloss")
    return a


def generate(page, mode, model=None):
    if mode == "masked":
        import torch
        from ilm.derivative_mask_writer import Writer

        torch.set_num_threads(1)
        reader = Writer.load(model) if model else Writer.load()
        record = reader.predict(page)
        unit = "words"
    else:
        from ilm.derivational_definition_baseline import Baseline

        reader = Baseline.load(model) if model else Baseline.load()
        record = reader.predict(page, {"edit": "transfer", "nearest": "nearest"}[mode])
        unit = "character_cells"
    return record, unit


def main():
    args = arguments()
    original = (
        args.image.read_bytes()
        if args.image
        else codec.source(
            args.head,
            args.base,
            args.affix,
            args.base_gloss,
            face=args.face or "primary",
        )
    )
    effective, plan = optics.prepare(original, args.known_face)
    plan.update(
        input_kind="image" if args.image else "typed",
        mode=args.mode,
        rendered_face=None if args.image else args.face or "primary",
        plan_only=args.plan_only,
    )
    outputs = {"source.png": original, "effective.png": effective}
    if not args.plan_only:
        record, unit = generate(effective, args.mode, args.model)
        answer = record.pop("png")
        wording = codec.read_answer(answer)
        if "text" in record and wording != record["text"]:
            raise ValueError("Emitted answer disagrees with its optical readback")
        plan.update(
            answer_sha256=optics.digest(answer),
            text=wording,
            length_unit=unit,
            record=record,
        )
        outputs["answer.png"] = answer
    outputs["trace.json"] = (
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = [
        f
        for f in ("source.png", "effective.png", "trace.json", "answer.png")
        if (args.out_dir / f).exists()
    ]
    if existing:
        raise FileExistsError(
            f"Choose an unused output directory (already contains {', '.join(existing)})"
        )
    for name, raw in outputs.items():
        (args.out_dir / name).write_bytes(raw)
    print(json.dumps(plan, ensure_ascii=False))


if __name__ == "__main__":
    main()
