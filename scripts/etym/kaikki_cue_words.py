"""Load the sealed two-sided TRAIN cue bank from its original PNGs and tile spans.

For side in bank.pairs[i], link = bank.links[side.row_id]. A cue's gloss and
translation spans each retain every occurrence (0-based, end exclusive). Slice
the corresponding link field to recover its original ink, including case.
"""

from hashlib import sha256
from io import BytesIO
import json
from typing import NamedTuple
from zipfile import ZipFile

from PIL import Image, ImageOps

from scripts.etym import prepare_kaikki_chinese_senses as data

PUBLIC = data.ROOT / "references/evidence/kaikki_translation_cues"
CENSUS_SHA = "cb7cd06247458d7173980d33edd60c4aad7350ba447d54b787ccb58010e8d22e"

Sequence = tuple[str, ...]
Spans = tuple[tuple[int, int], ...]


class Link(NamedTuple):
    head: Sequence
    example: Sequence
    gloss: Sequence
    translation: Sequence
    loc: tuple[int, int, int]


class Cue(NamedTuple):
    word: str
    gloss: Spans
    translation: Spans


class Side(NamedTuple):
    row_id: str
    cues: tuple[Cue, ...]


class Bank(NamedTuple):
    links: dict[str, Link]
    pairs: tuple[tuple[Side, Side], ...]
    palette: dict[str, bytes]


def _pictures(archive, palette):
    images = {}
    for filename in archive.namelist():
        raw = archive.read(filename)
        digest = sha256(raw).hexdigest()
        if filename != digest + ".png" or digest in images:
            raise ValueError("Invalid cue PNG address")
        with Image.open(BytesIO(raw)) as img:
            keys = data.read_strip(img)
            ink = ImageOps.invert(img)
            for i, key in enumerate(keys):
                if key not in palette:
                    palette[key] = ink.crop((32 * i, 0, 32 * (i + 1), 32)).tobytes()
        images[digest] = keys
    return images


def _spans(addresses, size):
    spans = tuple((a, b) for a, b in addresses)
    if not spans or any(not 0 <= a < b <= size for a, b in spans):
        raise ValueError("Cue word outside original strip")
    return spans


def load():
    """Return 968 TRAIN links and 2,090 ordered records of two witnessed sides."""
    receipt = (PUBLIC / "census.json").read_bytes()
    if sha256(receipt).hexdigest() != CENSUS_SHA:
        raise ValueError("Cue census changed")
    files = json.loads(receipt)["files"]
    for name in ("addresses.jsonl.gz", "pairs.jsonl.gz", "images.zip"):
        if data.native.hashfile(PUBLIC / name) != files[name]:
            raise ValueError(f"Changed TRAIN cue release: {name}")
    palette = {}
    with ZipFile(PUBLIC / "images.zip") as archive:
        images = _pictures(archive, palette)
    links = {}
    cues = {}
    for r in data.native.read_rows(PUBLIC / "addresses.jsonl.gz"):
        link = Link(**{f: images[h] for f, h in r["png"].items()}, loc=tuple(r["loc"]))
        links[r["id"]] = link
        cues[r["id"]] = {
            w: Cue(
                w,
                _spans(s["gloss"], len(link.gloss)),
                _spans(s["translation"], len(link.translation)),
            )
            for w, s in r["spans"].items()
        }
    pairs = []
    for r in data.native.read_rows(PUBLIC / "pairs.jsonl.gz"):
        left, right = (
            Side(row_id, tuple(cues[row_id][w] for w in ws))
            for row_id, ws in zip(r["rows"], r["witnesses"], strict=True)
        )
        pairs.append((left, right))
    return Bank(links, tuple(pairs), palette)
