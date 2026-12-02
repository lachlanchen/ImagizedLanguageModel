"""Read modern text in the five scanned Chinese editions, retaining conservative OCR lines privately."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess

import cv2
import fitz

from scripts.etym.prepare_reference_shelf import FILES, PRIVATE, PUBLIC, gray

KEYS = ("dou", "evolution-2", "illustrated", "evolution-supplement", "thousand")
CONFIG = "tesseract-chi_sim-psm3-v1"
OUTPUT = PUBLIC.with_name("reference_shelf_ocr.json")


@lru_cache(1)
def document(path):
    return fitz.open(path)


def page(job):
    path, number = job
    cv2.setNumThreads(1)
    doc = document(path)
    img = gray(doc[number - 1], 1100)
    # PGM avoids recompressing scanned JPEGs on every OCR call.
    data = f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode() + img.tobytes()
    cmd = [
        "tesseract",
        "stdin",
        "stdout",
        "-l",
        "chi_sim",
        "--psm",
        "3",
        "--dpi",
        "180",
        "tsv",
    ]
    result = subprocess.run(
        cmd,
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"OCR failure on page {number}")
    groups = defaultdict(list)
    for line in result.stdout.decode().splitlines()[1:]:
        cols = line.split("\t", 11)
        if len(cols) != 12 or cols[0] != "5" or not cols[-1].strip():
            continue
        groups[tuple(cols[2:5])].append(
            (cols[-1].strip(), float(cols[10]), tuple(map(int, cols[6:10])))
        )
    keep = []
    for items in groups.values():
        text = " ".join(t for t, c, b in items)
        text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
        if len(re.findall("[\u3400-\u9fff]", text)) < 4 or re.search(
            r"http|\.com|www\.|�", text, re.I
        ):
            continue
        conf = sum(c * len(t) for t, c, b in items) / sum(len(t) for t, c, b in items)
        if conf < 91 or min(c for t, c, b in items) < 72:
            continue
        boxes = [b for _, _, b in items]
        box = [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[0] + b[2] for b in boxes),
            max(b[1] + b[3] for b in boxes),
        ]
        keep.append((number, json.dumps(box), round(conf, 3), text))
    return number, len(groups), keep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    ap.add_argument("--share", type=Path, default=Path.home() / "Nutstore Files/Share")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    counts = json.loads(PUBLIC.read_text())
    quality = json.loads(PUBLIC.with_name("reference_shelf_quality.json").read_text())
    report = {}
    for key in KEYS:
        path = (
            args.share / "Books" if key == "evolution-2" else args.downloads
        ) / FILES[key]
        q = quality[key]["quarantined_pages"]
        with sqlite3.connect(PRIVATE / (key + ".sqlite3")) as db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS ocr_page(page INTEGER PRIMARY KEY, lines INTEGER, accepted INTEGER, config TEXT); CREATE TABLE IF NOT EXISTS ocr_line(page INTEGER,box TEXT,confidence REAL,text TEXT); CREATE INDEX IF NOT EXISTS ocr_by_page ON ocr_line(page);"
            )
            done = {
                row[0]
                for row in db.execute(
                    "SELECT page FROM ocr_page WHERE config=?", (CONFIG,)
                )
            }
            todo = [
                (str(path), p)
                for p in range(1, counts[key]["pages_or_spine_items"] + 1)
                if p not in done and p not in q
            ]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for num, n, accepted in pool.map(page, todo, chunksize=3):
                    db.execute(
                        "INSERT INTO ocr_page VALUES(?,?,?,?)",
                        (num, n, len(accepted), CONFIG),
                    )
                    db.executemany("INSERT INTO ocr_line VALUES(?,?,?,?)", accepted)
                    if num % 20 == 0:
                        db.commit()
            n, lines, kept = db.execute(
                "select count(*),sum(lines),sum(accepted) from ocr_page"
            ).fetchone()
            assert n + len(q) == counts[key]["pages_or_spine_items"]
            report[key] = dict(pages=n, lines=lines, accepted=kept, quarantined=q)
            print(key, report[key], flush=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
