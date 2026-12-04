"""Render typed Chinese, translate the image, and read the emitted English word images."""

import argparse
import json
from pathlib import Path

import torch

from ilm.visual_lm.word_run_translation import WordRunTranslator
from scripts.translate_visual_text import picture, transcribe
from scripts.write_visual_usage import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "text", help="Chinese to render in the original digital typeface"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Original generated English PNG"
    )
    parser.add_argument(
        "--input-png", type=Path, help="Save the pictured Chinese seen by the model"
    )
    parser.add_argument(
        "--trace", type=Path, help="Save refinement decisions and optical transcription"
    )
    parser.add_argument(
        "--model", type=Path, default=ROOT / "models/visual_word_run_translation"
    )
    parser.add_argument("--passes", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    requested = [x.resolve() for x in (args.output, args.input_png, args.trace) if x]
    if len(set(requested)) != len(requested):
        parser.error("Each output needs a separate file")
    source = picture(args.text)
    torch.set_num_threads(1)
    with torch.inference_mode():
        answer = WordRunTranslator.load(args.model).generate(source, passes=args.passes)
    raw = answer.pop("png")
    table = json.loads(
        (ROOT / "models/visual_translation_writer/readback.json").read_bytes()
    )
    reading = transcribe(raw, answer["length"], table)
    args.output.write_bytes(raw)
    if args.input_png:
        args.input_png.write_bytes(source)
    summary = dict(
        **reading, stop=answer["stop"], length=answer["length"], passes=answer["passes"]
    )
    if args.trace:
        args.trace.write_text(
            json.dumps(
                dict(**answer, readback=reading), ensure_ascii=False, allow_nan=False
            )
            + "\n"
        )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
