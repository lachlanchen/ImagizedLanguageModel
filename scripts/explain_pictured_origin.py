"""Answer a pictured English naming question with the ink of its dictionary page."""
import argparse
from pathlib import Path

from PIL import Image
import torch

from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter
from ilm.visual_lm.natural_reason import picture
from ilm.visual_lm.reason_passage import PassageReader
from scripts.evaluate_visual_clause_split import grouped_picture

MODELS = Path(__file__).resolve().parents[1] / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", required=True, type=Path, help="Headword row followed by an aligned dictionary passage")
    parser.add_argument("--question", required=True, type=Path, help="The pictured naming question used by the passage reader")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--writer", choices=("reader", "literal", "learned"), default="reader")
    args = parser.parse_args()
    if args.output.resolve() in {args.page.resolve(), args.question.resolve()}:
        parser.error("Choose a separate output path for the answer")
    torch.set_num_threads(1)
    reader = PassageReader(MODELS / "visual_reason_passage" / "contextual.npz")
    with Image.open(args.page) as page, Image.open(args.question) as question:
        selected, _ = reader.answer(page, question)
    answer = picture(selected)
    if selected and args.writer != "reader":
        writer = ClauseBoundaryWriter(MODELS / "visual_clause_boundary", args.writer)
        groups, _ = writer.answer(answer)
        answer = grouped_picture(groups) if any(groups) else picture([])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    answer.save(args.output, format="PNG", compress_level=1)


if __name__ == "__main__":
    main()
