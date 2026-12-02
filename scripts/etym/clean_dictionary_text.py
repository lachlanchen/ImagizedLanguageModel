"""Build auditable text fields and attach EPUB illustrations in their actual entry context."""

from collections import Counter, defaultdict
import hashlib
import html
import io
import json
from pathlib import Path
import posixpath
import re
import sqlite3
from zipfile import ZipFile
import argparse

from bs4 import BeautifulSoup, NavigableString
import cv2
import numpy as np
from PIL import Image
from pylatexenc.latex2text import LatexNodes2Text

from scripts.etym.parse_books import parse_jin, finish
from scripts.etym.prepare_reference_shelf import FILES, PRIVATE, PUBLIC, digest

OUTPUT = PUBLIC.with_name("reference_shelf_text.json")
TEX = re.compile(r"\\\((.*?)\\\)", re.S)


def clean(value):
    conv = LatexNodes2Text()
    text = TEX.sub(lambda m: conv.latex_to_text(m.group(1)), html.unescape(value))
    text = text.replace("\u00ad", "").replace("\u200b", "")
    text = " ".join(text.split()).strip()
    if re.search(r"\\[a-zA-Z]+|\\[()\[\]]|\ufffd", text):
        return ""
    return text


def entries(db, key, rag):
    db.execute("DROP TABLE IF EXISTS entry_plain")
    db.execute(
        "CREATE TABLE entry_plain(id INTEGER PRIMARY KEY REFERENCES text,head TEXT,body TEXT,locator TEXT)"
    )
    for idx, head, body, locator in db.execute("select id,head,body,locator from text"):
        plain = clean(body)
        if plain:
            db.execute(
                "insert into entry_plain values(?,?,?,?)", (idx, head, plain, locator)
            )
    result = {
        "plain_entries": db.execute("select count(*) from entry_plain").fetchone()[0]
    }
    if key == "ayto":
        return result
    kind = "roots" if key == "jin-root" else "affixes"
    stem = "root" if key == "jin-root" else "affix"
    source = rag / f"english-{stem}-dictionary-jin-pdf2tex/mathpix-exact/tex/book.tex"
    units, words = parse_jin(source, kind)
    heads = defaultdict(list)
    for head, loc in db.execute("select head,locator from entry_plain"):
        heads[head].append(json.loads(loc))
    db.execute("DROP TABLE IF EXISTS morphology")
    db.execute(
        "CREATE TABLE morphology(head TEXT,parts TEXT,pages TEXT,PRIMARY KEY(head,parts))"
    )
    for word in finish(units, words):
        if word.get("kind") != "word" or word.get("quality") != "validated":
            continue
        head = word["word"]
        if head not in heads:
            continue
        parts = [p["surface"] for p in word["morphemes"]]
        if not all(re.fullmatch("[a-z]+", p) for p in parts) or "".join(parts) != head:
            continue
        pages = sorted({n for loc in heads[head] for n in loc["pages"]})
        db.execute(
            "INSERT OR IGNORE INTO morphology VALUES(?,?,?)",
            (head, json.dumps(parts), json.dumps(pages)),
        )
    result.update(
        exact_morpheme_sequences=db.execute(
            "select count(*) from morphology"
        ).fetchone()[0],
        tex_sha256=digest(source),
    )
    return result


def chapter_entries(db, path):
    db.execute("DROP TABLE IF EXISTS entry_block")
    db.execute(
        "CREATE TABLE entry_block(head TEXT, locator TEXT PRIMARY KEY,segments TEXT)"
    )
    db.execute("CREATE INDEX ep_head ON entry_block(head)")
    stats = Counter()
    words = set()
    with ZipFile(path) as z:
        for page, file in db.execute("SELECT id,locator FROM source_page"):
            soup = BeautifulSoup(z.read(file), "html.parser")
            head = None
            for j, node in enumerate(soup.find_all(["h1", "h2", "h3", "p", "figure"])):
                if node.name in ("h1", "h2"):
                    head = None
                    continue
                if node.name == "h3":
                    text = node.get_text(" ", strip=True)
                    head = (
                        text
                        if re.fullmatch(
                            r"[\u3400-\u9fff](?:[（(][^()（）]{1,12}[）)])?", text
                        )
                        else None
                    )
                    continue
                if not head or node.find_parent(["p", "figure"]):
                    continue
                pieces = []
                for child in node.descendants:
                    if isinstance(child, NavigableString):
                        data = str(child).strip()
                        if data:
                            pieces.append({"text": data})
                    elif child.name == "img":
                        file_ref = posixpath.normpath(
                            posixpath.join(posixpath.dirname(file), child["src"])
                        )
                        with Image.open(io.BytesIO(z.read(file_ref))) as img:
                            pixels = np.asarray(img.convert("L"))
                        ok, encoded = cv2.imencode(
                            ".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 2]
                        )
                        if not ok:
                            raise ValueError(file_ref)
                        h = hashlib.sha256(encoded.tobytes()).hexdigest()
                        match = db.execute(
                            "SELECT id FROM ink WHERE page=? AND sha256=? ORDER BY id LIMIT 1",
                            (page, h),
                        ).fetchone()
                        if match:
                            pieces.append({"ink_id": match[0], "asset": file_ref})
                            stats["image_mentions"] += 1
                if pieces:
                    db.execute(
                        "INSERT INTO entry_block VALUES(?,?,?)",
                        (
                            head,
                            f"{file}#node-{j}",
                            json.dumps(pieces, ensure_ascii=False),
                        ),
                    )
                    stats["entry_blocks"] += 1
                    words.add(head)
    return dict(stats, distinct_headings=len(words))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    ap.add_argument(
        "--rag", type=Path, default=Path.home() / "Nutstore Files/Share/LLMRAG"
    )
    a = ap.parse_args()
    report = {}
    for key in ["ayto", "jin-root", "jin-affix", "oracle-epub"]:
        with sqlite3.connect(PRIVATE / (key + ".sqlite3")) as db:
            report[key] = (
                chapter_entries(db, a.downloads / FILES[key])
                if key == "oracle-epub"
                else entries(db, key, a.rag)
            )
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
