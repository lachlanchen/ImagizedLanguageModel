"""Build private, page-addressable text and ink records from the reference shelf."""

import argparse
import hashlib
import io
import json
import fcntl
import os
from collections import Counter
from pathlib import Path
import posixpath
import re
import sqlite3
from zipfile import ZipFile

from bs4 import BeautifulSoup
import cv2
import fitz
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "data/etym/private/reference_shelf"
PUBLIC = ROOT / "datasets/ilm_etym/reference_shelf_counts.json"
FILES = {
    "ayto": "Word Origins.pdf",
    "jin-root": "金正基-英语词根词典.pdf",
    "jin-affix": "金正基-英语词缀词典.pdf",
    "new-oriental": "新东方英语词根词典.pdf",
    "dou": "汉字字源_ 当代新说文解字.pdf",
    "dou-nutstore": "349515003-5B汉字字源-当代新说文解字-5D-窦文宇-窦勇-扫描版-pdf.pdf",
    "evolution-2": "892183580-汉字演变五百例-第2版.pdf",
    "illustrated": "图解汉字起源.pdf",
    "evolution-supplement": "汉字演变五百例及续编.pdf",
    "thousand": "细说汉字：1000个汉字的起源与演变.pdf",
    "oracle-epub": "甲骨文小字典.epub",
}
SCHEMA = """
CREATE TABLE source_page(id INTEGER PRIMARY KEY, locator TEXT, regions INTEGER);
CREATE TABLE ink(id INTEGER PRIMARY KEY,page INTEGER REFERENCES source_page,box TEXT,
    kind TEXT,png BLOB,sha256 TEXT);
CREATE TABLE text(id INTEGER PRIMARY KEY,locator TEXT,head TEXT,body TEXT,kind TEXT);
CREATE INDEX ink_page ON ink(page);
"""


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gray(page, width):
    scale = width / page.rect.width
    pix = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY, alpha=False
    )
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


def page_similarity(a, b):
    def thumb(pg):
        return cv2.resize(gray(pg, 210), (128, 160), interpolation=cv2.INTER_AREA)

    x, y = thumb(a), thumb(b)
    if np.array_equal(x, y):
        return 1.0
    if x.std() < 1 or y.std() < 1:
        return float(1 - abs(float(x.mean()) - float(y.mean())) / 255)
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


def crop_regions(img):
    # Remove long table rules only in the detector. Original grayscale is used for every crop.
    ink = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 29, 13
    )
    for size in [(90, 1), (1, 92)]:
        rule = cv2.morphologyEx(
            ink, cv2.MORPH_OPEN, np.ones((size[1], size[0]), np.uint8)
        )
        ink[rule != 0] = 0
    height, width = img.shape
    ink[: int(height * 0.025)] = 0
    ink[int(height * 0.97) :] = 0
    ink[:, : int(width * 0.025)] = 0
    ink[:, int(width * 0.975) :] = 0
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    contours = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for x, y, w, h in sorted(
        map(cv2.boundingRect, contours), key=lambda b: (b[1], b[0])
    ):
        if not (9 <= h <= 115 and 7 <= w <= width * 0.95 and w / h >= 0.37):
            continue
        mask = ink[y : y + h, x : x + w]
        if not 0.045 <= mask.mean() / 255 <= 0.69 or (mask != 0).sum() < 40:
            continue
        # Split long lines only at white gaps. Keep the rest intact if no gap exists.
        cuts = [0]
        while w - cuts[-1] > 7 * h:
            left = cuts[-1] + 3 * h
            right = min(w, cuts[-1] + 7 * h)
            whites = np.flatnonzero(mask[:, left:right].max(0) == 0)
            if not len(whites):
                break
            cuts.append(left + int(whites[-1]) + 1)
        cuts.append(w)
        for start, end in zip(cuts, cuts[1:]):
            if end - start < 6:
                continue
            yield (
                max(0, x + start - 1),
                max(0, y - 1),
                min(width, x + end + 1),
                min(height, y + h + 1),
            )


def add_ink(db, page, box, img, kind):
    ok, png = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("PNG encoding failed")
    buf = png.tobytes()
    db.execute(
        "INSERT INTO ink(page,box,kind,png,sha256) VALUES(?,?,?,?,?)",
        (page, json.dumps(box), kind, buf, hashlib.sha256(buf).hexdigest()),
    )


def structured(db, key, rag):
    if key == "ayto":
        source = rag / "word-origins-pdf2tex/json/entries.jsonl"
    else:
        name = (
            "english-" + ("root" if key == "jin-root" else "affix") + "-dictionary-jin"
        )
        source = (
            rag
            / "vocabulary-dictionaries-editorial-polish"
            / name
            / "new-color-editorial-version/output/json/entries-editorial.jsonl"
        )
    counts = Counter()
    seen = set()
    with source.open() as f:
        for line in f:
            row = json.loads(line)
            word = (row.get("headword") or "").strip()
            if key == "ayto":
                body = row["plain_text"].strip()
                loc = row["source_pages"]
            else:
                cells = row.get("cells") or []
                body = " ".join(" ".join(s.split()) for s in cells[1:])
                loc = [row["source_page"]]
                if (
                    word != word.lower()
                    or len(cells) < 2
                    or not re.search("[\u3400-\u9fff]", body)
                ):
                    counts["unaccepted"] += 1
                    continue
            if not re.fullmatch(r"[A-Za-z][A-Za-z' -]{0,48}", word) or len(body) < 4:
                counts["unaccepted"] += 1
                continue
            identity = (word, body)
            if identity in seen:
                counts["repeated"] += 1
                continue
            seen.add(identity)
            db.execute(
                "INSERT INTO text(locator,head,body,kind) VALUES(?,?,?,?)",
                (json.dumps({"id": row["id"], "pages": loc}), word, body, "entry"),
            )
            counts["accepted"] += 1
    return {"source_sha256": digest(source), **counts}


def pdf_book(db, path, key, rag, alias_path=None):
    stats = {}
    if key in ("ayto", "jin-root", "jin-affix"):
        stats["text_ingest"] = structured(db, key, rag)
    with fitz.open(path) as doc:
        matched = []
        if alias_path:
            with fitz.open(alias_path) as ref:
                if len(ref) == len(doc):
                    matched = [
                        round(page_similarity(pg, ref[i]), 5)
                        for i, pg in enumerate(doc)
                    ]
            stats["page_comparison"] = {
                "other": "jin-root",
                "pages": len(matched),
                "correlation_min": min(matched, default=None),
                "threshold": 0.95,
                "matched_pages": sum(x >= 0.95 for x in matched),
            }
        for i, pg in enumerate(doc):
            if matched and matched[i] >= 0.95:
                db.execute(
                    "INSERT INTO source_page VALUES(?,?,?)",
                    (i + 1, "jin-root#" + str(i + 1), 0),
                )
                continue
            img = gray(pg, 850)
            regions = list(crop_regions(img))
            db.execute(
                "INSERT INTO source_page VALUES(?,?,?)",
                (i + 1, f"pdf:{i+1}@{img.shape[1]}x{img.shape[0]}", len(regions)),
            )
            for box in regions:
                x, y, x2, y2 = box
                add_ink(db, i + 1, box, img[y:y2, x:x2], "printed region")
            if i % 100 == 0:
                db.commit()
    return stats


def epub_book(db, path):
    with ZipFile(path) as z:
        opf = next(n for n in z.namelist() if n.endswith(".opf"))
        pkg = BeautifulSoup(z.read(opf), "xml")
        hrefs = {n.get("id"): n.get("href") for n in pkg.find_all("item")}
        for i, entry in enumerate(pkg.find_all("itemref"), 1):
            html = posixpath.normpath(
                posixpath.join(posixpath.dirname(opf), hrefs[entry["idref"]])
            )
            soup = BeautifulSoup(z.read(html), "html.parser")
            nimg = 0
            for j, node in enumerate(soup.find_all("img")):
                imgpath = posixpath.normpath(
                    posixpath.join(posixpath.dirname(html), node["src"])
                )
                with Image.open(io.BytesIO(z.read(imgpath))) as im:
                    img = np.asarray(im.convert("L"))
                if min(img.shape) < 12 or img.std() < 4:
                    continue
                add_ink(
                    db,
                    i,
                    [0, 0, img.shape[1], img.shape[0]],
                    img,
                    "embedded illustration",
                )
                nimg += 1
            db.execute("INSERT INTO source_page VALUES(?,?,?)", (i, html, nimg))
            heading = ""
            for j, node in enumerate(soup.find_all(["h1", "h2", "h3", "p"])):
                value = node.get_text(" ", strip=True)
                if node.name.startswith("h"):
                    heading = value
                elif len(value) >= 8:
                    db.execute(
                        "INSERT INTO text(locator,head,body,kind) VALUES(?,?,?,?)",
                        (f"{html}#block-{j}", heading, value, "paragraph"),
                    )
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    ap.add_argument("--share", type=Path, default=Path.home() / "Nutstore Files/Share")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / ".extract.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        extract_volumes(args)


def extract_volumes(args):
    report = {}
    hashes = {}
    for key, name in FILES.items():
        path = (
            args.share / "Books"
            if key in ("dou-nutstore", "evolution-2")
            else args.downloads
        ) / name
        checksum = digest(path)
        if checksum in hashes:
            report[key] = {
                "title": name,
                "sha256": checksum,
                "same_file_as": hashes[checksum],
            }
            continue
        hashes[checksum] = key
        dest = PRIVATE / (key + ".sqlite3")
        if dest.exists():
            with sqlite3.connect(dest) as db:
                saved = json.loads(
                    db.execute("SELECT summary FROM receipt").fetchone()[0]
                )
            if saved["sha256"] != checksum:
                raise ValueError("Source changed: " + key)
            report[key] = saved
            continue
        tmp = dest.with_suffix(".building")
        if tmp.exists():
            tmp.unlink()
        with sqlite3.connect(tmp) as db:
            db.executescript(SCHEMA)
            if key == "oracle-epub":
                stats = epub_book(db, path)
            else:
                ref = (
                    args.downloads / FILES["jin-root"]
                    if key == "new-oriental"
                    else None
                )
                stats = pdf_book(db, path, key, args.share / "LLMRAG", ref)
            stats.update(
                title=name,
                sha256=checksum,
                pages_or_spine_items=db.execute(
                    "select count(*) from source_page"
                ).fetchone()[0],
                ink_regions=db.execute("select count(*) from ink").fetchone()[0],
                text_records=db.execute("select count(*) from text").fetchone()[0],
            )
            assert db.execute("pragma integrity_check").fetchone()[0] == "ok"
            db.execute("CREATE TABLE receipt(summary TEXT)")
            db.execute(
                "INSERT INTO receipt VALUES(?)",
                (json.dumps(stats, ensure_ascii=False),),
            )
        os.replace(tmp, dest)
        report[key] = stats
        print(
            key,
            stats["pages_or_spine_items"],
            stats["ink_regions"],
            stats["text_records"],
            flush=True,
        )
    PUBLIC.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
