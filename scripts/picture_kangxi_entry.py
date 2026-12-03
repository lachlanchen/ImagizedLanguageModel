"""Prepare a Kangxi entry as native ink for the historical passage writer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    from scripts.duan_passage_cpu import use_cpu_package

    use_cpu_package()

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from ilm.visual_lm.duan_page import pack_note, pack_reply, tile_key
from scripts.etym import duan_historical_evidence as historical
from scripts.etym import duan_passage_lines as lines
from scripts.etym import prepare_duan_commentary as data
from scripts.write_duan_glyph import png
from scripts.write_historical_passage import pack


def extend_ink(edition, headword):
    """Preserve the canonical face wherever it covers a source character."""
    missing = {c for _, _, _, text, _ in edition.lines[headword] for c in text}
    missing.add(headword)
    missing.difference_update(edition.keys)
    missing.discard(historical.MISSING)
    supplied, faces = {}, {}
    for family in ("HanaMinA", "HanaMinB"):
        if not missing:
            break
        path = Path("/usr/share/fonts/truetype/hanazono") / (family + ".ttf")
        with TTFont(path) as tt:
            cmap = tt.getBestCmap()
        face = ImageFont.truetype(str(path), 26, layout_engine=ImageFont.Layout.BASIC)
        faces[family] = data.hashfile(path)
        for c in sorted(missing):
            if cmap.get(ord(c), ".notdef") == ".notdef":
                continue
            tile = Image.new("L", (32, 32))
            draw = ImageDraw.Draw(tile)
            left, top, right, bottom = draw.textbbox(
                (16, 25), c, font=face, anchor="ms"
            )
            if right - left > 32 or bottom - top > 32:
                continue
            x = 16 + max(0, -left) - max(0, right - 32)
            y = 25 + max(0, -top) - max(0, bottom - 32)
            draw.text((x, y), c, font=face, fill=255, anchor="ms")
            if tile.getbbox():
                raw = tile.tobytes()
                key = tile_key(raw)
                edition.keys[c] = key
                edition.palette[key] = raw
                supplied[c] = dict(face=family, codepoint=f"U+{ord(c):04X}", tile=key)
                missing.remove(c)
    return dict(faces=faces, additions=supplied, unresolved=sorted(missing))


def prepare(headword, directory, hanazono=False):
    if len(headword) != 1:
        raise ValueError("Supply one dictionary headword")
    edition = historical.Evidence([headword])
    fallback = extend_ink(edition, headword) if hanazono else None
    units, _, records, omitted = lines.lookup(edition, headword)
    codes, tiles, _, _ = data.make_palette([dict(pairs=[(headword, "")])])
    if headword in codes:
        ink = tiles[codes[headword]]
    elif headword in edition.keys:
        ink = edition.palette[edition.keys[headword]]
    else:
        raise ValueError("The chosen typefaces cannot render the headword")
    key = tile_key(ink)
    head_png = png(pack_reply((key,), {key: ink}))
    page_png = png(pack(units, edition.palette))
    for record in records:
        record["png"] = sha256(
            png(pack_note(record["keys"], edition.palette))
        ).hexdigest()
    manifest = dict(
        edition="Kangxi zidian (1716), Open Kangxi typeset transcription",
        id="kangxi/" + headword,
        headword=headword,
        page=sha256(page_png).hexdigest(),
        units=records,
        omissions=omitted,
    )
    if fallback is not None:
        manifest["fallback"] = fallback
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        output = Path(tmp) / "entry"
        output.mkdir()
        (output / "head.png").write_bytes(head_png)
        (output / "page.png").write_bytes(page_png)
        (output / "witness.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        output.rename(directory)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headword", required=True)
    parser.add_argument(
        "--directory",
        type=Path,
        required=True,
        help="New directory for native PNGs and the source manifest",
    )
    parser.add_argument(
        "--hanazono",
        action="store_true",
        help="Use the installed HanaMinA/B faces for otherwise missing characters",
    )
    a = parser.parse_args()
    try:
        page = prepare(a.headword, a.directory, a.hanazono)
        print(len(page["units"]), "pictured source units")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
