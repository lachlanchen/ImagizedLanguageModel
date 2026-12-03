"""Write commentary from a pictured headword, lemma and a ruled historical evidence page."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import pickle

if __name__ == "__main__":
    from scripts.duan_passage_cpu import use_cpu_package

    use_cpu_package()

from PIL import Image
from ilm.visual_lm import duan_page as page
from ilm.visual_lm.duan_historical_passage import (
    HEAD,
    LEMMA,
    QUOTE,
    PassageWriter,
    Unit,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/duan_historical_passage/writer.pkl"
ALLOW_JOIN = 127
BLOCK_JOIN = 191


def pack(units, palette):
    if not units:
        return Image.new("L", (32, 32), 255)
    if len(units) > 32:
        raise ValueError("Too many evidence units")
    parts = [page.pack_note(u.keys, palette) for u in units]
    width = max(im.width for im in parts)
    im = Image.new(
        "L", (width, sum(part.height for part in parts) + 32 * (len(parts) - 1)), 255
    )
    y = 0
    for i, part in enumerate(parts):
        if i:
            im.paste(
                ALLOW_JOIN if units[i - 1].join_next else BLOCK_JOIN,
                (0, y, width, y + 32),
            )
            y += 32
        im.paste(part, (0, y))
        y += part.height
    return im


def unpack(image):
    if image.mode != "L" or image.width % 32 or image.height % 32:
        raise ValueError("Expected native grayscale grid")
    if image.size == (32, 32) and image.getextrema() == (255, 255):
        return (), {}
    units = []
    palette = {}
    top = 0
    for y in range(0, image.height + 32, 32):
        if y == image.height:
            join = False
        else:
            extrema = image.crop((0, y, image.width, y + 32)).getextrema()
            if extrema not in ((ALLOW_JOIN, ALLOW_JOIN), (BLOCK_JOIN, BLOCK_JOIN)):
                continue
            join = extrema == (ALLOW_JOIN, ALLOW_JOIN)
        if top >= y:
            raise ValueError("Empty evidence region")
        keys, ink = page.read_note(image.crop((0, top, image.width, y)))
        palette.update(ink)
        units.append(Unit(keys, join))
        top = y + 32
    if len(units) > 32:
        raise ValueError("Too many evidence units")
    return tuple(units), palette


def write(model, head_image, lemma_image, evidence_image, arm):
    head, ink = page.read_reply(head_image)
    lemma, lp = page.read_reply(lemma_image)
    units, ep = unpack(evidence_image)
    seq, v = model.write(head, lemma, units, arm)
    im = (
        page.pack_note(seq, model.literals | ink | lp | ep)
        if seq
        else Image.new("L", (32, 32), 255)
    )
    pieces = []
    lo = 0
    for token in v["frame"] or ():
        source, part = {
            HEAD: ("head", head),
            LEMMA: ("lemma", lemma),
            QUOTE: ("evidence", v["quote"]),
        }.get(token, ("training_literal", (token,)))
        pieces.append(dict(source=source, start=lo, end=lo + len(part)))
        lo += len(part)
    if lo != len(seq):
        raise ValueError("Answer provenance does not cover pixels")
    return im, v | dict(sequence=seq, pieces=pieces)


def attribute(trace, manifest, raw_page):
    """Bind the visual selection to a supplied historical witness after inference."""
    if sha256(raw_page).hexdigest() != manifest["page"]:
        raise ValueError("Witness sidecar names a different PNG")
    units = manifest["units"]
    from io import BytesIO

    with Image.open(BytesIO(raw_page)) as im:
        native, _ = unpack(im)
    if [(u.keys, u.join_next) for u in native] != [
        (tuple(u["keys"]), u["join_next"]) for u in units
    ]:
        raise ValueError("Sidecar units differ from evidence pixels")
    interval = trace["interval"]
    selected = units[slice(*interval)] if interval else []
    keys = tuple(k for u in selected for k in u["keys"])
    if keys != tuple(trace["quote"] or ()):
        raise ValueError("Selected quote differs from addressed source")
    return {key: manifest[key] for key in ("edition", "headword", "id", "page")} | {
        "units": [
            {k: u[k] for k in ("file", "line", "start", "end", "png")} for u in selected
        ]
    }


def restore(path=MODEL):
    with Path(path).open("rb") as f:
        w = pickle.load(f)
    if not isinstance(w, PassageWriter):
        raise ValueError("Wrong checkpoint")
    return w


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--lemma", type=Path, required=True)
    p.add_argument("--page", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--trace", type=Path)
    p.add_argument(
        "--witness", type=Path, help="Historical source sidecar for the supplied page"
    )
    p.add_argument(
        "--arm",
        choices=("learned", "bm25", "quote_only", "exchanged"),
        default="learned",
    )
    a = p.parse_args()
    with Image.open(a.head) as h, Image.open(a.lemma) as lemma, Image.open(a.page) as e:
        out, v = write(restore(a.model), h, lemma, e, a.arm)
    v["witness"] = (
        attribute(v, json.loads(a.witness.read_bytes()), a.page.read_bytes())
        if a.witness
        else None
    )
    out.save(a.output, format="PNG")
    if a.trace:
        a.trace.write_text(json.dumps(v, indent=2) + "\n")
    print(v["status"], len(v["sequence"]))
