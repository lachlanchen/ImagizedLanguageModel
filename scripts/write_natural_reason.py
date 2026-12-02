"""Answer a pictured explanation question with a PNG containing the model's emitted ink."""

import argparse
import json
from pathlib import Path
from PIL import Image
import torch
from ilm.visual_lm.natural_reason import VisualAnswerer, picture
from scripts.natural_reason_data import MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page", required=True, type=Path)
    p.add_argument("--question", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", type=Path, default=MODELS)
    p.add_argument(
        "--arm", choices=("common", "editorial", "source"), default="editorial"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    writer = VisualAnswerer.load(a.model, a.arm)
    with Image.open(a.page) as page, Image.open(a.question) as question:
        words, stopped = writer.answer(page, question)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    picture(words).save(a.output)
    print(json.dumps({"runs": len(words), "stopped": stopped, "png": str(a.output)}))


if __name__ == "__main__":
    main()
