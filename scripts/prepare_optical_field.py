"""Reserve book-held-out, nonoverlapping passages for the optical field comparison."""

import hashlib
import json
import re
import unicodedata

import numpy as np
import requests

from scripts.prepare_book_order_prior import GCS, RAW, ROOT, download

EVID = ROOT / "references/evidence/optical_field_v1"
WORK = ROOT / "artifacts/optical_field_v1"
MODEL = ROOT / "models/optical_field"
BIO = ROOT / "references/evidence/book_order_prior_v1/data.json"
PUNCT = str.maketrans(
    {"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-", "…": "..."}
)
WIDTH, LIMIT, SEED = 256, 80, 20261202


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def normalized(text):
    text = unicodedata.normalize("NFKC", text).translate(PUNCT)
    parts = []
    for paragraph in re.split(r"\n[ \t]*\n", text):
        line = "".join(c if 32 <= ord(c) <= 126 else " " for c in paragraph)
        if line.strip():
            parts.append(" ".join(line.split()))
    return "\n".join(parts)


def reserve():
    used = set()
    for family in ("causal_book_words_v1", "passage_selector_v1"):
        receipt = json.loads((EVID.parent / family / "data.json").read_text())
        used.update(b["name"] for b in receipt["books"]["gutenberg"])
    response = requests.get(
        "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o",
        params={
            "prefix": "test/",
            "maxResults": 1000,
            "fields": "items(name,size,generation)",
        },
        timeout=45,
    )
    response.raise_for_status()
    pool = [
        b
        for b in response.json()["items"]
        if b["name"].endswith(".txt")
        and b["name"] not in used
        and 100000 <= int(b["size"]) <= 950000
    ]
    pool.sort(key=lambda b: sha((str(SEED) + b["name"]).encode()))
    assert len(pool) >= 32
    return pool[:32]


def source(book):
    path = RAW / book["name"]
    download(
        GCS + book["name"] + "?generation=" + book["generation"],
        path,
        book.get("sha256"),
    )
    data = path.read_bytes()
    if "sha256" in book and sha(data) != book["sha256"]:
        raise ValueError("Changed source " + book["name"])
    return normalized(
        data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    ), sha(data)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    receipt = EVID / "books.json"
    old = json.loads(receipt.read_text()) if receipt.exists() else None
    books = json.loads(BIO.read_text())["books"]["train"]
    train = []
    for book in books:
        text, _ = source(book)
        start = max(0, (len(text) - 49152) // 2)
        train.append(text[start : start + 49152])
    assert len(train) == 96
    corpus = "\x00".join(train).lower()
    test = old["test"] if old else reserve()
    rows = []
    seen = set()
    for group, b in enumerate(test):
        text, digest = source(b)
        b["sha256"] = digest
        rng = np.random.default_rng(SEED + int(digest[:12], 16))
        candidates = np.array(
            [
                m.start(1)
                for m in re.finditer(r" ([A-Za-z]+)", text)
                if max(WIDTH, len(text) // 20)
                <= m.start(1)
                < len(text) * 19 // 20 - LIMIT
            ]
        )
        selected = []
        for pos in rng.permutation(candidates):
            pos = int(pos)
            if any(abs(pos - other) < WIDTH + LIMIT for other in selected):
                continue
            key = text[pos - 32 : pos + 32].lower()
            if key in corpus or key in seen:
                continue
            selected.append(pos)
            seen.add(key)
            rows.append(
                {
                    "book": group,
                    "position": pos,
                    "prefix": text[pos - WIDTH : pos],
                    "reference": text[pos : pos + LIMIT],
                }
            )
            if len(selected) == 32:
                break
        if len(selected) != 32:
            raise ValueError("Insufficient disjoint passages in " + b["name"])
    assert not ({b["sha256"] for b in books} & {b["sha256"] for b in test})
    assert len(set(b["sha256"] for b in test)) == 32
    put(WORK / "training.json", train)
    put(WORK / "test.json", rows)
    result = {
        "train": books,
        "test": test,
        "train_glyphs": [sum(map(len, train[:64])), sum(map(len, train[64:]))],
        "passages": len(rows),
        "prefix": WIDTH,
        "horizon": LIMIT,
        "files": {
            n: sha((WORK / n).read_bytes()) for n in ("training.json", "test.json")
        },
    }
    if old and old != result:
        raise ValueError("Reconstructed split differs from frozen manifest")
    put(receipt, result)
    print(result["train_glyphs"], len(rows), flush=True)


if __name__ == "__main__":
    main()
