"""Native TLA sentence images, isolated FIT rows and jointly freeze-bound references."""

from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unicodedata
from zipfile import ZipFile

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import regex

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "references/evidence/tla_translation_data_64"
PRIVATE = ROOT / "artifacts/tla_translation_data_64"
RECEIPT = PUBLIC / "preparation.json"
PROTOCOL = ROOT / "references/tla_translation_data_protocol.md"
FONTS = {
    k: Path("/usr/share/fonts/truetype/noto") / v
    for k, v in (
        ("source", "NotoSansEgyptianHieroglyphs-Regular.ttf"),
        ("target", "NotoSans-Regular.ttf"),
    )
}
AMENDMENT = ROOT / "references/tla_translation_data_amendment.md"
WHITE = bytes(1024)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def H(b):
    return sha256(b).hexdigest()


def file_hash(p):
    with Path(p).open("rb") as f:
        return sha256(f.read()).hexdigest()


def dump(obj):
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def records(p):
    with gzip.open(p, "rb") as f:
        yield from map(json.loads, f)


def words(raw):
    return tuple(tuple(w) for w in raw)


@lru_cache
def face(side):
    with TTFont(FONTS[side]) as tt:
        cmap = frozenset(tt.getBestCmap())
    return ImageFont.truetype(str(FONTS[side]), 29 if side == "source" else 23), cmap


@lru_cache(maxsize=8192)
def chip(side, g):
    font, cmap = face(side)
    check(
        all(ord(c) in cmap and unicodedata.category(c)[0] != "C" for c in g),
        "unsupported_glyph",
    )
    x0, y0, x1, y1 = font.getbbox(g, anchor="ls")
    check(x1 > x0 and y1 > y0, "empty_glyph")
    canvas = Image.new("L", (x1 - x0, y1 - y0))
    ImageDraw.Draw(canvas).text((-x0, -y0), g, fill=255, font=font, anchor="ls")
    if max(canvas.size) > 30:
        canvas.thumbnail((30, 30), Image.Resampling.LANCZOS)
    image = Image.new("L", (32, 32))
    y = (
        (32 - canvas.height) // 2
        if side == "source"
        else min(max(1, 24 + y0), 31 - canvas.height)
    )
    image.paste(canvas, ((32 - canvas.width) // 2, y))
    b = image.tobytes()
    check(b != WHITE, "empty_glyph")
    return H(b), b


def normalized(text, side):
    t = unicodedata.normalize("NFC", text) if side == "target" else text
    return "".join(" " if c.isspace() else c for c in t)


def encode(text, side, bank=None, surfaces=None):
    check(isinstance(text, str) and text.strip(), "empty_text")
    text = normalized(text, side)
    if side == "source":
        if "<" in text or ">" in text:
            raise ValueError("source_markup")
        if any(0x13430 <= ord(c) <= 0x1345F for c in text):
            raise ValueError("source_layout")
        if any(
            0xFE00 <= ord(c) <= 0xFE0F or 0xE0100 <= ord(c) <= 0xE01EF for c in text
        ):
            raise ValueError("source_variation")
        check(
            all(c == " " or 0x13000 <= ord(c) <= 0x1342F for c in text),
            "source_nonsign",
        )
    result = []
    for textword in text.split(" "):
        cells = []
        for g in regex.findall(r"\X", textword) if side == "target" else textword:
            key, b = chip(side, g)
            cells.append(key)
            if bank is not None:
                bank[key] = b
            if surfaces is not None:
                surfaces.setdefault(key, set()).add(g)
        result.append(tuple(cells))
    return tuple(result)


def render_known(text):
    return encode(text, "target")


def render_png(text):
    if not text:
        return pack((), {})
    bank = {}
    return pack(encode(text, "target", bank), bank)


def pack(seq, palette):
    seq = words(seq)
    if not seq:
        im = Image.new("L", (1, 32), 255)
    else:
        n = sum(map(len, seq)) + len(seq) - 1
        check(n > 0, "Zero cells must use ()")
        gray = np.full((32, n * 32), 255, np.uint8)
        i = 0
        for w in seq:
            for k in w:
                raw = palette[k]
                check(
                    len(raw) == 1024 and H(raw) == k and raw != WHITE,
                    "Bad native glyph",
                )
                gray[:, i * 32 : (i + 1) * 32] = 255 - np.frombuffer(
                    raw, np.uint8
                ).reshape(32, 32)
                i += 1
            i += 1
        im = Image.fromarray(gray)
    out = BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def read(png):
    with Image.open(BytesIO(png)) as im:
        check(
            im.format == "PNG" and im.mode == "L" and im.height == 32,
            "Bad native strip",
        )
        if im.width == 1:
            check(im.getextrema() == (255, 255), "Bad empty strip")
            return ()
        check(im.width % 32 == 0, "Partial tile")
        a = 255 - np.asarray(im)
    seq = [[]]
    for j in range(0, a.shape[1], 32):
        b = a[:, j : j + 32].tobytes()
        if b == WHITE:
            seq.append([])
        else:
            seq[-1].append(H(b))
    return words(seq)


@dataclass(frozen=True, slots=True)
class TrainRow:
    id: str
    source: tuple
    target: tuple
    component: str
    target_text: str


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    source: tuple
    png: bytes
    component: str
    corpus: str
    row: int
    source_text: str

    @property
    def keys(self):
        return self.source


@dataclass(frozen=True, slots=True)
class Ref:
    id: str
    alternatives: tuple
    entries: tuple


def checked(name, private=False):
    info = json.loads(RECEIPT.read_bytes())
    check(
        info["api_sha256"] == file_hash(__file__)
        and info["protocol_sha256"] == file_hash(PROTOCOL)
        and info["amendment_sha256"] == file_hash(AMENDMENT),
        "Changed codec or registration",
    )
    path = (PRIVATE if private else PUBLIC) / name
    check(file_hash(path) == info["files"][name], "Changed " + name)
    return path


def ink(name):
    out = {}
    with gzip.open(checked(name), "rb") as f:
        for b in iter(lambda: f.read(1024), b""):
            check(len(b) == 1024 and H(b) not in out, "Invalid palette")
            out[H(b)] = b
    return out


def train_palette():
    return ink("train.ink.gz")


def palette():
    return train_palette() | ink("sources.extra.ink.gz")


def readings():
    return {
        k: tuple(v)
        for k, v in json.loads(checked("train.readings.json").read_bytes()).items()
    }


def train():
    for r in records(checked("train.jsonl.gz")):
        yield TrainRow(
            r["id"],
            words(r["source"]),
            words(r["target"]),
            r["component"],
            r["target_text"],
        )


def inputs(split):
    check(split in ("dev", "test"), "Unknown panel")
    with ZipFile(checked(split + ".sources.zip")) as z:
        for r in records(checked(split + ".sources.jsonl.gz")):
            b = z.read(r["member"])
            w = words(r["source"])
            check(H(b) == r["png_sha256"] and read(b) == w, "Changed source PNG")
            yield Source(
                r["id"], w, b, r["component"], r["corpus"], r["row"], r["source_text"]
            )


def references(split, *, freeze_path, freeze_sha256):
    check(split in ("dev", "test"), "Unknown panel")
    path = Path(freeze_path)
    check(file_hash(path) == freeze_sha256, "Wrong external release SHA")
    joint = json.loads(path.read_bytes())
    check(file_hash(RECEIPT) in joint["bindings"].values(), "Unbound TLA data")
    for prefix in ("", "test_"):
        for base in ("emissions.json", "pixels.zip"):
            member = prefix + base
            check(
                file_hash(path.parent / member) == joint["files"][member],
                "Incomplete joint freeze",
            )
    for r in records(checked(split + ".references.jsonl.gz", private=True)):
        entries = tuple(dict(e, target=words(e["target"])) for e in r["entries"])
        yield Ref(r["id"], tuple(dict.fromkeys(e["target"] for e in entries)), entries)
