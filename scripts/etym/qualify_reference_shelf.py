"""Qualify book ink for masked training, preserving all original candidates privately."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

import fitz

from scripts.etym.prepare_reference_shelf import FILES, PRIVATE, PUBLIC, gray

OUTPUT = PUBLIC.with_name("reference_shelf_quality.json")


def check():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    audit = json.loads(PUBLIC.read_text())
    report = {}
    for key, entry in audit.items():
        if not entry.get("ink_regions"):
            continue
        flagged = []
        if key == "evolution-supplement":
            with fitz.open(args.downloads / FILES[key]) as doc:
                for i, pg in enumerate(doc, 1):
                    fitz.TOOLS.mupdf_warnings()
                    gray(pg, 850)
                    if fitz.TOOLS.mupdf_warnings().strip():
                        flagged.append(i)
        with sqlite3.connect(PRIVATE / (key + ".sqlite3")) as db:
            db.execute("DROP TABLE IF EXISTS clean_ink")
            db.execute("CREATE TABLE clean_ink(id INTEGER PRIMARY KEY REFERENCES ink)")
            seen = set()
            counts = Counter()
            keep = []
            for idx, page, box, kind, h in db.execute(
                "SELECT id,page,box,kind,sha256 FROM ink ORDER BY id"
            ):
                x0, y0, x1, y1 = json.loads(box)
                w = x1 - x0
                height = y1 - y0
                if page in flagged:
                    counts["decoder_warning"] += 1
                elif kind == "printed region" and (
                    min(w, height) < 11 or w / height > 13 or w / height < 0.45
                ):
                    counts["size"] += 1
                elif h in seen:
                    counts["duplicate_image"] += 1
                else:
                    keep.append((idx,))
                    seen.add(h)
            db.executemany("INSERT INTO clean_ink VALUES(?)", keep)
            assert len(keep) + sum(counts.values()) == entry["ink_regions"]
            report[key] = {
                "eligible": len(keep),
                "candidate": entry["ink_regions"],
                "exclusions": counts,
                "quarantined_pages": flagged,
            }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    check()
