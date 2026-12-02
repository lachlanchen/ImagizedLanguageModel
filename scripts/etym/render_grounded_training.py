"""Render verified source, question and answer pages with system Pango (use /usr/bin/python3)."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import struct

import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "data/etym/private/natural_origin_reasons"
ANNOTATIONS = ROOT / "datasets/ilm_etym/origin_reasons/grounded_training.jsonl"
QUESTION = "What explanation does this dictionary entry give for the name or sense?"
FONT = "Noto Sans 21"
WIDTH = 736
MARGIN = 18


def digest(blob):
    return sha256(blob).hexdigest()


def paragraphs(path):
    return list(map(json.loads, path.read_text().splitlines()))


def draw(text, path):
    ctx = PangoCairo.FontMap.get_default().create_context()
    PangoCairo.context_set_resolution(ctx, 72)
    layout = Pango.Layout.new(ctx)
    layout.set_font_description(Pango.FontDescription.from_string(FONT))
    layout.set_width((WIDTH - 2 * MARGIN) * Pango.SCALE)
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_spacing(3 * Pango.SCALE)
    layout.set_text(text, -1)
    missing = layout.get_unknown_glyphs_count()
    subprocess.run(
        [
            "pango-view",
            "-q",
            "--pixels",
            "--font",
            FONT,
            "--background",
            "white",
            "--margin",
            str(MARGIN),
            "--spacing",
            "3",
            "--width",
            str(WIDTH - 2 * MARGIN),
            "--wrap",
            "word-char",
            "--output",
            str(path),
            "/dev/stdin",
        ],
        input=text,
        text=True,
        check=True,
    )
    data = path.read_bytes()
    width, height = struct.unpack(">II", data[16:24])
    return dict(sha256=digest(data), width=width, height=height, missing_glyphs=missing)


def build(out):
    if out.exists():
        raise FileExistsError(out)
    entries = paragraphs(ANNOTATIONS)
    sources = {
        (r["source_sha"], r["head"], r["sense"]): r
        for r in paragraphs(PRIVATE / "joined.jsonl")
    }
    if (
        len(entries) != 32
        or len({(r["source_sha"], r["head"], r["sense"]) for r in entries}) != 32
    ):
        raise ValueError("Expected 32 distinct reviewed training records")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "bundles"
        stage.mkdir()
        records = []
        for i, a in enumerate(entries):
            source = sources[a["source_sha"], a["head"], a["sense"]]
            text = source["source"]
            assert (
                source["split"] == a["split"] == "train"
                and source["family"] == a["family"]
            )
            assert digest(text.encode()) == a["source_sha"]
            assert a["evidence"] and all(
                0 <= lo < hi <= len(text) for lo, hi in a["evidence"]
            )
            row = dict(head=a["head"], status=a["status"], source_sha=a["source_sha"])
            if a["status"] == "quarantine":
                assert a["answer"] is None
                records.append(
                    dict(
                        **row,
                        eligible=False,
                        reason="source premise requires corroboration",
                    )
                )
                continue
            folder = stage / f"{i+1:02}"
            folder.mkdir()
            values = dict(
                page=a["head"] + "\n\n" + text, question=QUESTION, answer=a["answer"]
            )
            figures = {
                name: draw(value, folder / (name + ".png"))
                for name, value in values.items()
            }
            eligible = all(f["missing_glyphs"] == 0 for f in figures.values())
            records.append(
                dict(**row, eligible=eligible, directory=folder.name, images=figures)
            )
        receipt = dict(
            annotations_sha=digest(ANNOTATIONS.read_bytes()),
            question=QUESTION,
            font=FONT,
            pango=Pango.version_string(),
            cairo=cairo.cairo_version_string(),
            reviewed=len(entries),
            statuses=dict(Counter(r["status"] for r in entries)),
            eligible=sum(r["eligible"] for r in records),
            missing_glyphs=sum(
                f["missing_glyphs"]
                for r in records
                for f in r.get("images", {}).values()
            ),
            records=records,
        )
        (stage / "manifest.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )
        stage.rename(out)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, default=PRIVATE / "pictured-grounded-training"
    )
    result = build(p.parse_args().output)
    print(
        {k: result[k] for k in ("reviewed", "eligible", "missing_glyphs", "statuses")}
    )
