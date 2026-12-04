"""Render a typed Chinese sentence and translate its PNG using a trained visual writer."""

import argparse
import json
from pathlib import Path

import torch

from ilm.visual_lm.translation_memory import TranslationMemory
from ilm.visual_lm.translation_writer import Translator
from scripts.etym import prepare_kaikki_chinese_senses as renderer
from scripts import write_visual_translation as cli
from scripts.write_visual_usage import png, native


def picture(text):
    text = renderer.clean(text)
    if not text:
        raise ValueError("A sentence must contain visible text")
    keys, ink, missing = renderer.charset_bank(text)
    if missing:
        raise ValueError("Font lacks " + ", ".join(v["codepoint"] for v in missing))
    return png(renderer.strip(renderer.encode(text, keys), ink))


def transcribe(raw, length, table):
    keys = native(raw)[0] if length else ()
    if len(keys) != length:
        raise ValueError("Readback has the wrong number of cells")
    result = []
    ambiguous = []
    for position, k in enumerate(keys):
        candidates = table.get(k, [])
        ascii_chars = [c for c in candidates if c.isascii()]
        if len(candidates) == 1:
            result.append(candidates[0])
        else:
            result.append(ascii_chars[0] if len(ascii_chars) == 1 else "�")
            ambiguous.append({"position": position, "candidates": candidates})
    return {"text": "".join(result), "uncertain": ambiguous}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", help="Chinese sentence to render in the training typeface")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--input-png", type=Path, help="Also save the original input pixels")
    p.add_argument(
        "--readback",
        type=Path,
        help="Save an optional JSON transcription and ambiguous glyphs",
    )
    p.add_argument(
        "--mode", choices=("free", "hybrid", "nearest", "lexical"), default="hybrid"
    )
    p.add_argument("--model", type=Path, default=cli.MODEL / "genuine")
    p.add_argument("--memory", type=Path, default=cli.BANK)
    args = p.parse_args()
    original = picture(args.text)
    torch.set_num_threads(1)
    model = Translator.load(args.model)
    bank = None if args.mode == "free" else TranslationMemory.load(args.memory)
    output, stop, length, _ = cli.answer(model, bank, original, args.mode)
    args.output.write_bytes(output)
    if args.input_png:
        args.input_png.write_bytes(original)
    if args.readback:
        table = json.loads((cli.MODEL / "readback.json").read_bytes())
        reading = transcribe(output, length, table)
        args.readback.write_text(
            json.dumps(
                dict(**reading, stop=stop, length=length), ensure_ascii=False, indent=2
            )
            + "\n"
        )
    print(stop, length)


if __name__ == "__main__":
    main()
