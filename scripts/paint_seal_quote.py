"""Render a traditional Chinese quotation with □ at the headword position."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
from ilm.seal_gloss_ink import CELL, Ink, NEGATIVE


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "references/evidence/shuowen_usage_data"
MASK = "□"


def load_cells():
    prep = (DATA / "preparation.json").read_bytes()
    if sha256(prep).hexdigest() != "55e4002c9622b7109d8a0ed2d3ba367759e34e8908829f30ced46955a7eaa2a1":
        raise ValueError("Different quotation font inventory")
    pins = json.loads(prep)["files"]
    def verified(name):
        raw = (DATA / name).read_bytes()
        if sha256(raw).hexdigest() != pins[name]:
            raise ValueError("Different quotation asset " + name)
        return raw
    glyphs = json.loads(verified("glyphs.json"))
    keys = sorted({r["key"] for r in glyphs.values()})
    raw = gzip.decompress(verified("tiles.bin.gz"))
    if len(raw) != len(keys) * CELL**2:
        raise ValueError("Wrong quotation palette length")
    palette = {k:raw[i*CELL**2:(i+1)*CELL**2] for i,k in enumerate(keys)}
    painter = Ink.load()
    cells = {ch:painter.palette[k] for ch,k in painter.keys.items()}
    for ch, record in glyphs.items():
        ink = palette[record["key"]]
        if sha256(ink).hexdigest() != record["key"] or cells.get(ch,ink) != ink:
            raise ValueError("Training and quoted glyph cells differ")
        cells[ch] = ink
    return cells


def paint(text, cells):
    if text.count(MASK) != 1:
        raise ValueError("Place exactly one □ where the seal headword belongs")
    missing = sorted(set(text) - cells.keys() - {MASK})
    if missing:
        raise ValueError("No registered rendering for " + " ".join(missing))
    im = Image.new("L", (CELL*len(text), CELL), 127)
    for i,ch in enumerate(text):
        if ch != MASK:
            im.paste(Image.frombytes("L",(CELL,CELL),cells[ch].translate(NEGATIVE)), (i*CELL,0))
    stream = BytesIO()
    im.save(stream,format="PNG",compress_level=6,optimize=False)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    args.output.write_bytes(paint(args.text,load_cells()))


if __name__ == "__main__":
    main()
