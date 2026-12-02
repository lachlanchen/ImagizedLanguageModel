"""Measure release readers on OCR-verified headword ink from the two private Jin editions."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import os
import re
import sqlite3
import subprocess

from bs4 import BeautifulSoup
import cv2
import fitz
import numpy as np
import torch

from scripts.etym.prepare_reference_shelf import PRIVATE, FILES, gray
from scripts.etym.dictionary_parts import RELEASE, H, W, read_json
from scripts.train_dictionary_parts import EVID, write_json
from scripts.write_dictionary_part import Reader


def characters(image, word):
    img = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    img = cv2.copyMakeBorder(img, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    data = f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode() + img.tobytes()
    res = subprocess.run(
        [
            "tesseract",
            "stdin",
            "stdout",
            "-l",
            "eng",
            "--psm",
            "6",
            "-c",
            "hocr_char_boxes=1",
            "hocr",
        ],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        check=True,
    )
    for node in BeautifulSoup(res.stdout, "html.parser").select(".ocrx_word"):
        chars = [
            n
            for n in node.select(".ocrx_cinfo")
            if re.fullmatch("[a-zA-Z]", n.get_text(strip=True))
        ]
        if "".join(n.get_text(strip=True) for n in chars).lower() != word:
            continue
        boxes = [
            tuple(
                map(
                    int,
                    re.search(r"x_bboxes (\d+) (\d+) (\d+) (\d+)", n["title"]).groups(),
                )
            )
            for n in chars
        ]
        x1 = min(b[0] for b in boxes)
        x2 = max(b[2] for b in boxes)
        y1 = min(b[1] for b in boxes)
        y2 = max(b[3] for b in boxes)
        if y2 <= y1 or x2 <= x1 or any(b[2] <= b[0] for b in boxes):
            continue
        ink = 255 - img

        def shape(width):
            return min(W, max(1, round(16 * width / (y2 - y1))))

        direct = np.zeros((H, W), np.uint8)
        w = shape(x2 - x1)
        direct[7:23, -w:] = cv2.resize(
            ink[y1:y2, x1:x2], (w, 16), interpolation=cv2.INTER_AREA
        )
        aligned = np.zeros_like(direct)
        for i, (a, _, b, _) in enumerate(boxes):
            cw = min(9, shape(b - a))
            left = W - 9 * len(word) + 9 * i + (9 - cw) // 2
            aligned[7:23, left : left + cw] = cv2.resize(
                ink[y1:y2, a:b], (cw, 16), interpolation=cv2.INTER_AREA
            )
        return direct, aligned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument(
        "--rag", type=Path, default=Path.home() / "Nutstore Files/Share/LLMRAG"
    )
    a = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    dest = EVID / "private_scan.json"
    if dest.exists():
        raise FileExistsError("Existing scan evaluation")
    train = [r for r in read_json(RELEASE / "en.jsonl.gz") if r["split"] == "train"]
    heads = {r["word"] for r in train}
    bases = {r["family"] for r in train}
    labels = {r["part"] for r in train}
    targets = defaultdict(set)
    candidate = {}
    for key in ["jin-affix", "jin-root"]:
        with sqlite3.connect(PRIVATE / (key + ".sqlite3")) as db:
            candidate[key] = {}
            for word, raw in db.execute("select head,parts from morphology"):
                p = json.loads(raw)
                if (
                    len(p) > 1
                    and len(word) <= 16
                    and p[-1] in labels
                    and word not in heads
                    and "".join(p[:-1]) not in bases
                ):
                    targets[word].add(p[-1])
                    candidate[key][word] = p[-1]
    verified = {}
    src = Counter()
    for key in candidate:
        slug = key.split("-")[1]
        path = (
            a.rag
            / f"vocabulary-dictionaries-editorial-polish/english-{slug}-dictionary-jin/new-color-editorial-version/output/json/entries-editorial.jsonl"
        )
        with fitz.open(a.downloads / FILES[key]) as doc, path.open() as lines:
            for line in lines:
                r = json.loads(line)
                w = r.get("headword")
                if w not in candidate[key] or len(targets[w]) != 1 or w in verified:
                    continue
                if not r.get("cell_bboxes") or not r["cell_bboxes"][0]:
                    continue
                pg = r["source_page"]
                img = gray(doc[pg - 1], 1600)
                x, y, x2, y2 = (
                    np.array(r["cell_bboxes"][0])
                    * [img.shape[1], img.shape[0], img.shape[1], img.shape[0]]
                ).astype(int)
                crop = img[max(0, y - 3) : y2 + 4, max(0, x - 3) : x2 + 4]
                if crop.size == 0:
                    continue
                result = characters(crop, w)
                if result is not None:
                    verified[w] = (candidate[key][w], key, pg, *result)
                    src[key] += 1
    if not verified:
        raise RuntimeError("No OCR-verified crops")
    private = PRIVATE / "scan_test.npz"
    np.savez_compressed(
        private,
        words=list(verified),
        parts=[v[0] for v in verified.values()],
        books=[v[1] for v in verified.values()],
        pages=[v[2] for v in verified.values()],
        direct=np.stack([v[3] for v in verified.values()]),
        aligned=np.stack([v[4] for v in verified.values()]),
    )
    scores = {}
    with np.load(private, allow_pickle=False) as inputs:
        for arm in ("supervised", "book_warm", "one_face", "two_faces"):
            reader = Reader(arm)
            scores[arm] = {}
            for view in ("direct", "aligned"):
                idx = reader.read(inputs[view], "en")
                pred = [reader.labels[j][1] for j in idx]
                scores[arm][view] = int((np.array(pred) == inputs["parts"]).sum())
    write_json(
        dest,
        dict(
            unambiguous_eligible=sum(len(v) == 1 for v in targets.values()),
            verified=len(verified),
            verified_sources=src,
            correct=scores,
        ),
    )


if __name__ == "__main__":
    main()
