"""Repaint the admitted FIT glyphs and compare every restored PNG and tile position."""

from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from PIL import Image, ImageFont, ImageOps

from ilm.seal_gloss_ink import CELL, DEFAULT, Ink
from scripts.prepare_seal_gloss_ink import EVID, FONTS, edition, fit_rows, packed

MANIFEST = "dcbf8c546ae44e921d31c845bee109f098cdeed71bd0bfb1e7e42caf3f0159ae"


def direct_tiles(painter):
    fonts = {}
    for name, path, index, pin in FONTS:
        edition.checked_file(Path(path), pin)
        fonts[name] = ImageFont.truetype(
            path, 26, index=index, layout_engine=ImageFont.Layout.BASIC
        )
    manifest = json.loads((DEFAULT / "manifest.json").read_bytes())
    for filename, pin in manifest["files"].items():
        edition.checked_file(DEFAULT / filename, pin)
    tiles = {}
    for r in json.loads((DEFAULT / "glyphs.json").read_bytes()):
        ch = r["char"]
        # Compose the raw FreeType mask at its own origin instead of using ImageDraw.text.
        mask, (dx, dy) = fonts[r["face"]].getmask2(ch, mode="L", anchor="ms")
        w, h = mask.size
        x = max(0, min(16 + dx, CELL - w))
        y = max(0, min(25 + dy, CELL - h))
        tile = Image.new("L", (CELL, CELL))
        tile.paste(Image.frombytes("L", mask.size, bytes(mask)), (x, y))
        key = sha256(tile.tobytes()).hexdigest()
        edition.check(
            key == r["key"] == painter.keys[ch]
            and tile.tobytes() == painter.palette[key],
            "Font mask replay failed",
        )
        tiles[ch] = ImageOps.invert(tile)
    return tiles


def main():
    start, cpu = perf_counter(), process_time()
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[
        -1
    ].strip().lstrip("/")
    limits = {
        k: (group / k).read_text().strip() for k in ("memory.max", "memory.swap.max")
    }
    edition.check(
        len(os.sched_getaffinity(0)) == 1
        and int(limits["memory.max"]) <= 2**31
        and limits["memory.swap.max"] == "0",
        "Run under resource ceiling",
    )
    t = perf_counter()
    painter = Ink.load(expected_sha256=MANIFEST)
    load_seconds = perf_counter() - t
    tiles = direct_tiles(painter)
    rows = fit_rows()
    ledger = []
    seconds = 0.0
    counts = Counter()
    examples = {}
    for i, r in enumerate(rows):
        record = dict(id=r["id"], fit_ordinal=i, xu_id=r["xu_id"])
        for field in ("gloss", "radical"):
            text = r[field]
            t = perf_counter()
            raw = painter.render(text)
            seconds += perf_counter() - t
            with Image.open(BytesIO(raw)) as actual:
                edition.check(
                    actual.mode == "L" and actual.size == (CELL * len(text), CELL),
                    "Incorrect strip",
                )
                for j, ch in enumerate(text):
                    cut = actual.crop((j * CELL, 0, (j + 1) * CELL, CELL))
                    edition.check(
                        cut.tobytes() == tiles[ch].tobytes(), "Changed position pixels"
                    )
            expected = Image.new("L", (CELL * len(text), CELL), 255)
            for j, ch in enumerate(text):
                expected.paste(tiles[ch], (j * CELL, 0))
            f = BytesIO()
            expected.save(f, format="PNG", compress_level=6, optimize=False)
            edition.check(f.getvalue() == raw, "Changed PNG encoding")
            record[field + "_png"] = sha256(raw).hexdigest()
            example = field + "_with_supplementary"
            if example not in examples and any(ord(ch) > 65535 for ch in text):
                examples[example] = (
                    raw,
                    dict(
                        fit_ordinal=i,
                        xu_id=r["xu_id"],
                        text=text,
                        png_sha256=record[field + "_png"],
                    ),
                )
            counts[field + "_strips"] += 1
            counts[field + "_cells"] += len(text)
        ledger.append(record)
    with TemporaryDirectory(dir=EVID.parent) as tmp:
        dest = Path(tmp) / "release"
        dest.mkdir()
        index = dest / "fit_rows.jsonl.gz"
        index.write_bytes(gzip.compress(b"".join(map(packed, ledger)), mtime=0))
        for name, (raw, _) in examples.items():
            (dest / (name + ".png")).write_bytes(raw)
        result = dict(
            manifest_sha256=MANIFEST,
            rows_sha256=edition.file_hash(index),
            direct_repainted_tiles=len(tiles),
            counts=dict(counts),
            examples={k: v[1] for k, v in examples.items()},
            painter_restore_seconds=load_seconds,
            all_render_calls_seconds=seconds,
            renderer_calls=2 * len(rows),
            code_sha256=edition.file_hash(Path(__file__)),
            cpu_seconds=process_time() - cpu,
            wall_seconds=perf_counter() - start,
            affinity=sorted(os.sched_getaffinity(0)),
            cgroup=limits
            | {
                k: (group / k).read_text().strip()
                for k in ("memory.peak", "memory.swap.peak")
            },
        )
        (dest / "replay.json").write_bytes(packed(result))
        dest.rename(EVID)
    print(edition.file_hash(EVID / "replay.json"), counts)


if __name__ == "__main__":
    main()
