"""Independently repaint sealed Xu reference strips after the new joint release."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter

from fontTools.ttLib import TTFont
from PIL import Image, ImageFont, ImageOps

from ilm.seal_gloss_ink import Ink
from scripts.etym import shuowen_usage_data as data
from scripts.etym import shuowen_codh_source as codh
from scripts.prepare_seal_gloss_ink import FONTS


def physical_mask(font, ch):
    mask, (dx, dy) = font.getmask2(ch, mode="L", anchor="ms")
    w, h = mask.size
    if w > 32 or h > 32 or not w or not h:
        return None
    glyph = Image.frombytes("L", mask.size, bytes(mask))
    if not glyph.getbbox():
        return None
    out = Image.new("L", (32, 32))
    out.paste(glyph, (min(max(0, 16 + dx), 32 - w), min(max(0, 25 + dy), 32 - h)))
    return out.tobytes()


def repaint(chars):
    tiles = {}
    for _, path, index, pin in FONTS:
        codh.checked_file(Path(path), pin)
        font = ImageFont.truetype(
            path, 26, index=index, layout_engine=ImageFont.Layout.BASIC
        )
        with TTFont(path, fontNumber=index, lazy=True) as ft:
            table = ft.getBestCmap()
            rejected = {
                None,
                physical_mask(font, "\U0010ffff"),
                physical_mask(font, "\ufffd"),
            }
            for ch in chars - tiles.keys():
                glyph = table.get(ord(ch))
                if glyph is None or not ft.getGlyphID(glyph):
                    continue
                raw = physical_mask(font, ch)
                if raw not in rejected:
                    tiles[ch] = raw
    return tiles


def main(native_pin):
    start = perf_counter()
    refs = {s: list(data.references(s, native_pin)) for s in ("dev", "test")}
    chars = {ch for block in refs.values() for r in block for ch in r["gloss"]}
    tiles = repaint(chars)
    known = Ink.load(
        expected_sha256="dcbf8c546ae44e921d31c845bee109f098cdeed71bd0bfb1e7e42caf3f0159ae"
    )
    out = {}
    for split, rows in refs.items():
        counted = Counter()
        unknown = set()
        outside = []
        addresses = sha256()
        for r in rows:
            text = r["gloss"]
            expected = [codh.digest(tiles[c]) if c in tiles else None for c in text]
            codh.check(
                r["target_keys"] == expected and r["body_keys"] == expected[:-1],
                "Target position mismatch",
            )
            counted["rows"] += 1
            counted["body_cells"] += len(text) - 1
            counted["all_cells"] += len(text)
            counted["missing_cells"] += expected.count(None)
            counted["alias_rows"] += bool(r["target_aliases"])
            more = [c for c in text if c not in known.keys]
            outside.extend(more)
            counted["rows_with_character_outside_fit_painter"] += bool(more)
            unknown.update(c for c in more if c not in tiles)
            if None in expected:
                codh.check(
                    r["target_png"] is None and r["target_png_bytes"] is None,
                    "Synthetic missing glyph",
                )
            else:
                strip = Image.new("L", (32 * len(expected), 32))
                for j, c in enumerate(text):
                    if c in known.keys:
                        codh.check(
                            tiles[c] == known.palette[known.keys[c]],
                            "FIT pixel mismatch",
                        )
                    strip.paste(
                        ImageOps.invert(Image.frombytes("L", (32, 32), tiles[c])),
                        (32 * j, 0),
                    )
                b = BytesIO()
                strip.save(b, format="PNG", compress_level=6, optimize=False)
                codh.check(
                    b.getvalue() == r["target_png_bytes"]
                    and codh.digest(b.getvalue()) == r["target_png"],
                    "Reference PNG mismatch",
                )
                counted["replayed_whole_pngs"] += 1
            addresses.update(
                codh.dump([r["id"], r["xu_id"], r["target_keys"], r["target_png"]])
                + b"\n"
            )
        out[split] = dict(
            counts=counted,
            outside_fit_types=len(set(outside)),
            outside_fit_occurrences=len(outside),
            unrenderable_types=len(unknown),
            ordered_address_digest=addresses.hexdigest(),
        )
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[-1].lstrip("/")
    result = dict(
        native_sha256=native_pin,
        preparation_sha256=data.PREPARATION_SHA,
        split=out,
        references=len(chars),
        adapted_types_absent_from_fit_painter=len(chars - known.keys.keys()),
        physically_distinct=len(set(tiles.values())),
        script_sha256=codh.file_hash(Path(__file__)),
        reference_adapter_sha256=codh.file_hash(
            codh.ROOT / "scripts/etym/shuowen_usage_reference_ink.py"
        ),
        seconds=perf_counter() - start,
        cpu=sorted(os.sched_getaffinity(0)),
        cgroup={
            k: (cg / k).read_text().strip()
            for k in (
                "memory.max",
                "memory.swap.max",
                "memory.swap.peak",
                "memory.peak",
            )
        },
    )
    path = data.PUBLIC / "reference_replay.json"
    with path.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    print(codh.file_hash(path), json.dumps(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    main(parser.parse_args().freeze_sha256)
