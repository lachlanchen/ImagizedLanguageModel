"""Write the selected visual edit to a PNG with a released CPU model."""

import argparse
from pathlib import Path

from PIL import Image
import torch

from ilm.visual_lm.edit_utility import EditUtility, proposals
from ilm.visual_lm.standalone_page import answer_image, unpack
from scripts.train_standalone_sentence import ROOT, png
from scripts.write_context_span_writer import MODEL as POINTER, restore

MODEL = ROOT / "models/edit_utility/model.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--pointer", type=Path, default=POINTER)
    parser.add_argument("--page", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--restricted", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with Image.open(args.page) as image:
        if image.format != "PNG":
            raise ValueError("Expected an aligned five-band PNG")
        page, palette = unpack(image)
    choices = proposals(restore(args.pointer), page, palette)
    answer = EditUtility.load(args.model).choose(choices, restricted=args.restricted)
    args.output.write_bytes(png(answer_image(answer, palette, {})))


if __name__ == "__main__":
    main()
