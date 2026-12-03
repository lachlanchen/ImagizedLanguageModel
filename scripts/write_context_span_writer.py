"""Apply a saved visual span writer to one native five-band PNG on CPU."""

import argparse
from pathlib import Path

from PIL import Image
from safetensors.torch import load_model
import torch

from ilm.visual_lm.context_span_writer import SpanWriter
from ilm.visual_lm.standalone_page import answer_image, unpack
from scripts.train_standalone_sentence import ROOT, png

MODEL = ROOT / "models/context_span_writer/model.safetensors"


def restore(path):
    model = SpanWriter()
    load_model(model, str(path), strict=True, device="cpu")
    return model.eval()


@torch.inference_mode()
def write_page(model, image):
    page, palette = unpack(image)
    words, _ = model.write(model.prepare(page, palette))
    return png(answer_image(words, palette, {}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--page", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with Image.open(args.page) as im:
        if im.format != "PNG":
            raise ValueError("Expected a five-band source PNG")
        output = write_page(restore(args.model), im)
    args.output.write_bytes(output)


if __name__ == "__main__":
    main()
