"""Answer a pictured explanation question with a PNG containing the model's emitted ink."""

import argparse
import json
from pathlib import Path
from PIL import Image
import torch
from ilm.visual_lm.natural_reason import VisualAnswerer, picture
from ilm.visual_lm.reason_passage import PassageReader
from scripts.natural_reason_data import MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page", required=True, type=Path)
    p.add_argument("--question", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument(
        "--arm",
        choices=(
            "common",
            "editorial",
            "source",
            "contextual",
            "minimal",
            "crop",
            "whole",
            "ordinary",
            "paired",
        ),
        default="editorial",
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    with Image.open(a.page) as page, Image.open(a.question) as question:
        if a.arm in {"contextual", "minimal"}:
            directory = a.model or MODELS.with_name("visual_reason_passage")
            reader = PassageReader(directory / (a.arm + ".npz"))
            words, _ = reader.answer(page, question)
            stopped = True
        else:
            if a.arm in {"crop", "whole"}:
                writer = VisualAnswerer.load(
                    a.model or MODELS.with_name("visual_suffix_writer"),
                    a.arm,
                    atlas_path=MODELS / "atlas.zip",
                )
            elif a.arm in {"ordinary", "paired"}:
                writer = VisualAnswerer.load(
                    a.model or MODELS.with_name("paired_reason_revision"), a.arm
                )
            else:
                writer = VisualAnswerer.load(a.model or MODELS, a.arm)
            words, stopped = writer.answer(page, question)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    picture(words).save(a.output)
    print(json.dumps({"runs": len(words), "stopped": stopped, "png": str(a.output)}))


if __name__ == "__main__":
    main()
