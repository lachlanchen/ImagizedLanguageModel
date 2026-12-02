"""Write a two-sentence revision of one aligned English sentence image."""
import argparse
from pathlib import Path

from PIL import Image

from ilm.visual_lm.clause_split import ClauseSplitter
from scripts.evaluate_visual_clause_split import MODEL, grouped_picture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", choices=("literal", "referent", "first", "pointer"), default="referent")
    parser.add_argument("--model", type=Path, help="Directory containing the selected fitted model")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output path to preserve the input image")
    if args.arm in ("first", "pointer"):
        from ilm.visual_lm.subject_pointer import PicturedSubjectWriter

        writer = PicturedSubjectWriter(args.model or MODEL.with_name("pictured_subject_pointer"), args.arm)
    else:
        writer = ClauseSplitter(args.model or MODEL, args.arm)
    with Image.open(args.input) as src:
        groups, decision = writer.answer(src)
    grouped_picture(groups).save(args.output, format="PNG", compress_level=1)
    print(f"{len(groups)} sentence group(s) from {decision['source_words']} visual words")


if __name__ == "__main__":
    main()
