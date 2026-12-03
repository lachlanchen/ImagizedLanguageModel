"""Read a printed note and quote its clause from a pictured Shuowen entry."""

import argparse
from pathlib import Path

from PIL import Image
from safetensors.torch import load_model
import torch

from ilm.visual_lm.duan_page import pack_reply, read_note, read_page
from ilm.visual_lm.duan_reader import DuanReader, NoteExample, encode

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/duan_commentary/model.safetensors"


def restore(path=MODEL):
    model = DuanReader()
    load_model(model, str(path), strict=True, device="cpu")
    return model.eval()


@torch.inference_mode()
def read_answer(model, page_image, note_image, arm="learned"):
    clauses, palette = read_page(page_image)
    query, _ = read_note(note_image)
    example = NoteExample.prepare(encode(query), tuple(encode(c) for c in clauses))
    index = model.choose(example, arm)
    return index, pack_reply(clauses[index], palette)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, required=True)
    parser.add_argument("--note", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--arm", choices=("learned", "lexical", "first"), default="learned"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with Image.open(args.page) as page, Image.open(args.note) as note:
        if page.format != "PNG" or note.format != "PNG":
            parser.error("The page and note must be PNG images")
        index, reply = read_answer(restore(args.model), page, note, args.arm)
    reply.save(args.output, format="PNG")
    print(f"Selected clause {index + 1}")


if __name__ == "__main__":
    main()
