"""Build a FIT-only native glyph inventory using the pinned Duan and HanaMin typefaces."""

from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import fontTools
from fontTools import ttLib
from PIL import Image, ImageDraw, ImageFont, features

from ilm import seal_gloss_ink as raster
from scripts.etym import shuowen_codh_source as edition
from scripts.etym import shuowen_seal_gloss_data as data

FIT_SHA = "64404290766cda0857614a108c01ad17e152a4f9f8ceb5cfd213463a5c4b67e3"
PREP_SHA = "aa7e28df0116954bf88f29388a341d28d67b039d26ebded413efb1244f0431b5"
EVID = data.ROOT / "references/evidence/seal_gloss_ink"
FONTS = (
    (
        "Noto Sans CJK TC",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        3,
        "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    ),
    (
        "HanaMinA",
        "/usr/share/fonts/truetype/hanazono/HanaMinA.ttf",
        0,
        "7ca87559414474848fc513a8d8eb42d5b0f8194c30c2abdfbfedff5398ec88d7",
    ),
    (
        "HanaMinB",
        "/usr/share/fonts/truetype/hanazono/HanaMinB.ttf",
        0,
        "829543436cdf7b4c6730e2af5806fa406f8ddf0d4b656e0cd49c58d4db1c8d3c",
    ),
)
NOTICES = (
    (
        "fonts-noto-cjk",
        "849f4ea9c214fa4ac3593b770c699f387534b11ce671264c1b10d85bdcb5997b",
    ),
    (
        "fonts-hanazono",
        "79d939010df236c3b257bec8b3efdc17c9fb603970695a73a0e155fab6672ed2",
    ),
)


def packed(value):
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def fit_rows():
    edition.checked_file(data.RECEIPT, PREP_SHA)
    edition.checked_file(data.PUBLIC / "fit.jsonl.gz", FIT_SHA)
    rows = list(data.train())
    edition.check(
        len(rows) == len({r["id"] for r in rows}) == 5626
        and all(
            r["split"] == "fit" and data.short_gloss(r["text"]) == r["gloss"]
            for r in rows
        ),
        "Wrong FIT inputs",
    )
    return rows


def tile(font, char):
    # Shared Duan native cell: 26 pixels at a common baseline, shifting only to avoid clipping.
    image = Image.new("L", (raster.CELL, raster.CELL))
    draw = ImageDraw.Draw(image)
    x, y = 16, 25
    left, top, right, bottom = draw.textbbox((x, y), char, font=font, anchor="ms")
    if right - left > raster.CELL or bottom - top > raster.CELL:
        return None
    x += max(0, -left) - max(0, right - raster.CELL)
    y += max(0, -top) - max(0, bottom - raster.CELL)
    draw.text((x, y), char, font=font, anchor="ms", fill=255)
    return image.tobytes() if image.getbbox() else None


def build(directory, rows):
    wanted = set(c for r in rows for field in ("gloss", "radical") for c in r[field])
    records, bank = {}, {}
    font_rows = []
    for name, path, index, pin in FONTS:
        edition.checked_file(Path(path), pin)
        font = ImageFont.truetype(
            path, 26, index=index, layout_engine=ImageFont.Layout.BASIC
        )
        with ttLib.TTFont(path, fontNumber=index, lazy=True) as tt:
            cmap = tt.getBestCmap()
            edition.check(
                tt["name"].getDebugName(1) == name and 0x10FFFF not in cmap,
                "Unexpected font face",
            )
            # FreeType paints its missing-glyph bitmap for U+10FFFF and the mapped
            # replacement character for U+FFFD. Reject either actual pixel pattern.
            tofu = {tile(font, "\U0010ffff"), tile(font, "\ufffd")}
            font_rows.append(
                dict(
                    face=name,
                    index=index,
                    file=Path(path).name,
                    sha256=pin,
                    version=tt["name"].getDebugName(5),
                    copyright=tt["name"].getDebugName(0),
                    rejected_placeholder_keys=sorted(
                        sha256(b).hexdigest() for b in tofu if b
                    ),
                )
            )
            for char in sorted(wanted - records.keys()):
                glyph = cmap.get(ord(char), ".notdef")
                gid = tt.getGlyphID(glyph)
                if not gid or glyph == ".notdef":
                    continue
                raw = tile(font, char)
                if not raw or raw in tofu:
                    continue
                key = sha256(raw).hexdigest()
                edition.check(bank.setdefault(key, raw) == raw, "Tile digest collision")
                records[char] = dict(
                    char=char,
                    codepoint=f"U+{ord(char):04X}",
                    key=key,
                    face=name,
                    glyph=glyph,
                    gid=gid,
                )
    (directory / "glyphs.json").write_bytes(
        packed([records[c] for c in sorted(records)])
    )
    (directory / "tiles.bin.gz").write_bytes(
        gzip.compress(b"".join(bank[k] for k in sorted(bank)), mtime=0)
    )
    for package, pin in NOTICES:
        notice = Path("/usr/share/doc") / package / "copyright"
        edition.checked_file(notice, pin)
        (directory / (package + ".LICENSE.txt")).write_bytes(notice.read_bytes())
    census = {}
    for field in ("gloss", "radical"):
        occurrences = Counter(c for r in rows for c in r[field])
        census[field] = dict(
            rows=len(rows),
            distinct_strings=len({r[field] for r in rows}),
            characters=sum(occurrences.values()),
            distinct_characters=len(occurrences),
            supported_characters=sum(n for c, n in occurrences.items() if c in records),
            fully_renderable_rows=sum(
                all(c in records for c in r[field]) for r in rows
            ),
            supplementary_occurrences=sum(
                n for c, n in occurrences.items() if ord(c) > 65535
            ),
            supplementary_types=sum(ord(c) > 65535 for c in occurrences),
        )
    painter = raster.Ink({c: r["key"] for c, r in records.items()}, bank)
    manifest = dict(
        format="seal-gloss-ink-v1",
        files={p.name: edition.file_hash(p) for p in sorted(directory.iterdir())},
        fonts=font_rows,
        fit_sha256=FIT_SHA,
        preparation_sha256=PREP_SHA,
        census=census,
        distinct_characters=len(wanted),
        supported_characters=len(records),
        distinct_ink=len(bank),
        missing=sorted(wanted - records.keys()),
        aliases={k: v for k, v in sorted(painter.readings.items()) if len(v) > 1},
        by_face=dict(Counter(r["face"] for r in records.values())),
        tile_order="Ascending SHA-256 of 1024 row-major 8-bit ink intensities, zero background.",
        geometry="32 by 32 pixels per codepoint; 26-pixel grayscale outline raster, ms anchor (16,25), BASIC layout. Display grayscale is 255 minus ink.",
        library_versions=dict(
            pillow=Image.__version__,
            freetype=features.version("freetype2"),
            fonttools=fontTools.__version__,
        ),
        source="Admitted FIT split of the 1873 Shuowen seal study; original Chinese Xu openings and radical fields from Shuowen.org revision 6553a350763ce4feca2c5d1cc2cad7e594dc2975.",
        painter_sha256=edition.file_hash(Path(raster.__file__)),
        builder_sha256=edition.file_hash(Path(__file__)),
    )
    (directory / "manifest.json").write_bytes(packed(manifest))


def main():
    edition.check(len(os.sched_getaffinity(0)) == 1, "Pin one CPU")
    if raster.DEFAULT.exists():
        raise FileExistsError(raster.DEFAULT)
    with TemporaryDirectory(dir=raster.DEFAULT.parent) as directory:
        stage = Path(directory) / "ink"
        stage.mkdir()
        build(stage, fit_rows())
        raster.Ink.load(stage)
        stage.rename(raster.DEFAULT)
    print(edition.file_hash(raster.DEFAULT / "manifest.json"))


if __name__ == "__main__":
    main()
