"""Public pictured Huadong lines and private, addressed Schwartz edition readback."""

import gzip
import json
from functools import lru_cache
from hashlib import sha256
from zipfile import ZipFile

import fitz

from scripts.etym import qualify_oracle_meanings as old

PUBLIC = old.ROOT / "references/evidence/hyz_accounts"
PRIVATE = old.ROOT / "artifacts/hyz_accounts"
PDF = old.PRIVATE / "hyz.full.pdf"


def digest(b):
    return sha256(b).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def authenticated(name):
    receipt = json.loads((PUBLIC / "preparation.json").read_bytes())
    path = PUBLIC / name
    require(digest(path.read_bytes()) == receipt["files"][name], f"Changed {name}")
    return path


def cases():
    """New admitted lines only, in publisher group order."""
    with gzip.open(authenticated("accounts.jsonl.gz"), "rb") as rows:
        yield from map(json.loads, rows)


@lru_cache(maxsize=1)
def _pixels():
    return authenticated("pixels.zip")


def image(case, kind="rubbing"):
    addr = case["source"][kind]
    with ZipFile(_pixels()) as z:
        payload = z.read(addr["png_sha256"] + ".png")
    require(digest(payload) == addr["png_sha256"], "Changed strip")
    return payload


@lru_cache(maxsize=1)
def _edition():
    require(digest(PDF.read_bytes()) == old.FILES[PDF.name][1], "Changed volume")
    return fitz.open(PDF)


def read_answer(case):
    """Return original English lines in private memory, preserving printed line breaks."""
    lines = []
    for address in case["english"]:
        page = _edition()[address["page"] - 1]
        blocks = page.get_text(
            "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        )["blocks"]
        line = blocks[address["block"]]["lines"][address["line"]]
        text = "".join(s["text"] for s in line["spans"]).strip()
        require(
            [round(v, 2) for v in line["bbox"]] == address["bbox"]
            and digest(text.encode()) == address["line_sha256"],
            "Changed translation line",
        )
        lines.append(text)
    return "\n".join(lines)


def inputs(kind="rubbing"):
    """Yield only the opaque line address and picture for each admitted account."""
    for record in cases():
        yield record["reader_id"], image(record, kind)
