"""Extract word rows from the private editorial coordinates without a test transcript."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import cv2
import fitz
import numpy as np

from ilm.visual_lm.word_strip import normalize_strip
from scripts.etym.dictionary_parts import RELEASE, read_json
from scripts.etym.prepare_reference_shelf import PRIVATE, FILES, gray


def first_line(crop):
    if min(crop.shape) < 3:
        return None
    fg = crop < min(180, np.percentile(crop, 90) - 38)
    mask = fg.sum(1) >= 2
    spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    for y, y2 in spans:
        if y2 - y >= 5 and fg[y:y2].sum() >= 18:
            return crop[max(0, y - 1) : min(len(crop), y2 + 1)]
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--rag", type=Path, default=Path.home() / "Nutstore Files/Share/LLMRAG"
    )
    p.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    a = p.parse_args()
    cv2.setNumThreads(1)
    test = {
        r["word"]: r["part"]
        for r in read_json(RELEASE / "en.jsonl.gz")
        if r["split"] == "test"
    }
    with sqlite3.connect(PRIVATE / "ayto.sqlite3") as db:
        reserved_ayto = set(test) & {
            r[0] for r in db.execute("select head from entry_plain")
        }
    arrays = []
    words = []
    keys = []
    verified = set(np.load(PRIVATE / "scan_test.npz", allow_pickle=False)["words"])
    for key in ["jin-root", "jin-affix"]:
        slug = key.split("-")[1]
        file = (
            a.rag
            / f"vocabulary-dictionaries-editorial-polish/english-{slug}-dictionary-jin/new-color-editorial-version/output/json/entries-editorial.jsonl"
        )
        with fitz.open(a.downloads / FILES[key]) as doc, file.open() as f:

            @lru_cache(maxsize=2)
            def pg(num):
                return gray(doc[num - 1], 1600)

            for line in f:
                r = json.loads(line)
                word = r.get("headword")
                if (
                    not word
                    or not re.fullmatch("[a-z]{2,16}", word)
                    or not r["cell_bboxes"]
                    or not r["cell_bboxes"][0]
                ):
                    continue
                img = pg(r["source_page"])
                x, y, x2, y2 = (
                    np.array(r["cell_bboxes"][0])
                    * [img.shape[1], img.shape[0], img.shape[1], img.shape[0]]
                ).astype(int)
                seg = first_line(img[max(0, y - 1) : y2 + 2, max(0, x - 2) : x2 + 2])
                if seg is None:
                    continue
                frame = normalize_strip(seg)
                if not frame.any():
                    continue
                keys.append(key)
                words.append(word)
                arrays.append(frame)

    def reserve(word):
        key = hashlib.sha256(("jin-print-v1|" + word).encode()).hexdigest()[:12]
        return int(key, 16) % 5 == 0

    splits = [
        "excluded"
        if w in verified or w in reserved_ayto
        else "test"
        if reserve(w)
        else "train"
        for w in words
    ]
    # One record per case for held accuracy, while retaining all training observations.
    seen = set()
    for i, (w, s) in enumerate(zip(words, splits)):
        if s == "test":
            if w in seen:
                splits[i] = "repeat"
            seen.add(w)
    out = PRIVATE / "word_strip_training.npz"
    np.savez_compressed(
        out, ink=np.stack(arrays), words=words, books=keys, splits=splits
    )
    images = {}
    with fitz.open(a.downloads / FILES["ayto"]) as doc:
        for pg in doc:
            for block in pg.get_text("dict")["blocks"]:
                for ln in block.get("lines", []):
                    for s in ln["spans"]:
                        word = s["text"].strip()
                        if (
                            word not in reserved_ayto
                            or word in images
                            or s["font"] != "Helvetica-Bold"
                        ):
                            continue
                        box = fitz.Rect(s["bbox"])
                        pix = pg.get_pixmap(
                            matrix=fitz.Matrix(3, 3), colorspace=fitz.csGRAY, clip=box
                        )
                        frame = normalize_strip(
                            np.frombuffer(pix.samples, np.uint8).reshape(
                                pix.height, pix.width
                            )
                        )
                        if frame.any():
                            images[word] = frame
    np.savez_compressed(
        PRIVATE / "ayto_scan_test.npz",
        reserved=sorted(reserved_ayto),
        words=list(images),
        parts=[test[w] for w in images],
        ink=np.stack(list(images.values())),
    )
    print(
        "Jin",
        len(arrays),
        {s: splits.count(s) for s in set(splits)},
        "Ayto",
        len(images),
        len(reserved_ayto),
    )


if __name__ == "__main__":
    main()
