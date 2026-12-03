"""Write a commentary PNG from one native lemma PNG and a trusted fitted state."""

import argparse
from io import BytesIO
from pathlib import Path
import pickle

from PIL import Image
from ilm.visual_lm.duan_page import pack_note, read_reply
from ilm.visual_lm.duan_writer import GlyphWriter

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/duan_glyph_writer/writer.pkl"


def restore(path):
    with Path(path).open("rb") as f:
        w = pickle.load(f)
    if not isinstance(w, GlyphWriter):
        raise ValueError("Incorrect fitted model")
    return w


def png(im):
    stream = BytesIO()
    im.save(stream, format="PNG")
    return stream.getvalue()


def write(writer, image, global_only=False):
    lemma, _ = read_reply(image)
    policy = writer.policy(None if global_only else lemma)
    output, stop = policy.generate()
    answer = (
        pack_note(output, writer.palette) if output else Image.new("L", (32, 32), 255)
    )
    return answer, dict(stop=stop, sequence=output, neighbours=list(policy.neighbours))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--lemma", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--global-only", action="store_true")
    args = p.parse_args()
    with Image.open(args.lemma) as image:
        answer, record = write(restore(args.model), image, args.global_only)
    answer.save(args.output, format="PNG")
    print(record["stop"], len(record["sequence"]))
