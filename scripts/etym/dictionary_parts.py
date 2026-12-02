"""Create headword-disjoint labelled records and render their input and answer images."""

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import gzip
import hashlib
import json
import re

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "datasets/ilm_etym"
RELEASE = CORPUS / "pictured_parts"
WORK = ROOT / "artifacts/book_parts_v1"
MODEL = ROOT / "models/dictionary_parts"
FONTS = [
    Path("/usr/share/fonts/opentype/noto") / ("Noto" + face + "CJK-Regular.ttc")
    for face in ("Sans", "Serif")
]
W, H = 144, 32
DOMAINS = ("en", "zh")


def split_of(domain, family):
    code = hashlib.sha256(("ilm-parts-v1|" + domain + "|" + family).encode()).digest()
    return "test" if int.from_bytes(code[:8], "big") % 5 == 0 else "train"


def read_json(path):
    with gzip.open(path, "rt", encoding="utf8") as source:
        for line in source:
            yield json.loads(line)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def typeface(face, latin):
    if face < 2:
        return FONTS[face], 2
    base = Path("/usr/share/fonts/truetype")
    paths = {
        2: ("dejavu/DejaVuSerif.ttf", "arphic/ukai.ttc"),
        3: ("liberation/LiberationSerif-Regular.ttf", "arphic/uming.ttc"),
    }
    return base / paths[face][0 if latin else 1], 0


@lru_cache(maxsize=16)
def font(face, size):
    path, index = typeface(face, size == 16)
    return ImageFont.truetype(str(path), size, index=index)


@lru_cache(maxsize=8)
def coverage(face, latin):
    path, index = typeface(face, latin)
    with TTFont(path, fontNumber=index) as ttf:
        return frozenset(ttf.getBestCmap())


@lru_cache(maxsize=24000)
def cell(letter, face):
    latin = letter.isascii()
    w = 9 if latin else H
    image = Image.new("L", (w, H))
    facefont = font(face, 16 if latin else 30)
    # Fit individual English letters to a common advance, retaining the shared baseline.
    if latin:
        buffer = Image.new("L", (25, H))
        ImageDraw.Draw(buffer).text((1, 22), letter, 255, font=facefont, anchor="ls")
        bbox = buffer.getbbox()
        if bbox:
            strip = buffer.crop((bbox[0], 0, bbox[2], H))
            if strip.width > w:
                strip = strip.resize((w, H), Image.Resampling.LANCZOS)
            image.paste(strip, ((w - strip.width) // 2, 0))
    else:
        ImageDraw.Draw(image).text(
            (w // 2, H // 2), letter, 255, font=facefont, anchor="mm"
        )
    return np.asarray(image)


def render(word, face=0):
    if not word:
        raise ValueError("Expected a nonempty headword")
    return np.concatenate([cell(ch, face) for ch in word], axis=1)


def canvas(word, face=0):
    ink = render(word, face)
    if ink.shape[1] > W:
        raise ValueError("Input exceeds the 144-pixel frame")
    out = np.zeros((H, W), np.uint8)
    out[:, -ink.shape[1] :] = ink
    return out


def candidates(domain, coverage):
    if domain == "en":
        for r in read_json(CORPUS / "en/words.jsonl.gz"):
            p = r.get("morphemes", [])
            w = r["word"]
            if len(p) != 2 or not re.fullmatch("[a-z]{2,16}", w):
                continue
            a, b = p
            suffix = b["form"].removeprefix("-")
            if (
                (a.get("kind"), b.get("kind")) != ("base", "suffix")
                or not re.fullmatch("[a-z]+", a["form"])
                or not re.fullmatch("[a-z]+", suffix)
            ):
                continue
            if a["form"] + suffix == w:
                yield w, suffix, a["form"], r["etymology_number"]
    else:
        for r in read_json(CORPUS / "zh/shuowen.jsonl.gz"):
            w = r["char"]
            parts = r.get("phonetic", [])
            if len(w) != 1 or len(parts) != 1 or len(parts[0]) != 1 or parts[0] == w:
                continue
            if all(ord(ch) in coverage for ch in [w, parts[0]]):
                yield w, parts[0], w, r["id"]


def build():
    RELEASE.mkdir(parents=True, exist_ok=True)
    coverage = set.intersection(
        *(set(TTFont(path, fontNumber=2).getBestCmap()) for path in FONTS)
    )
    stats = {}
    for domain in DOMAINS:
        heads = defaultdict(dict)
        for word, label, family, source in candidates(domain, coverage):
            heads[word].setdefault((label, family), []).append(source)
        rows = []
        for w, analyses in sorted(heads.items()):
            if len(analyses) != 1:
                continue
            (((label, family), ids),) = analyses.items()
            rows.append(
                dict(
                    word=w,
                    part=label,
                    family=family,
                    source_ids=sorted(set(ids)),
                    split=split_of(domain, family),
                )
            )
        freq = Counter(r["part"] for r in rows if r["split"] == "train")
        kept = [r for r in rows if freq[r["part"]] >= 8]
        file = RELEASE / (domain + ".jsonl.gz")
        with file.open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mtime=0, mode="wb"
        ) as z:
            for r in kept:
                z.write(
                    (
                        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                    ).encode()
                )
        train = {r["family"] for r in kept if r["split"] == "train"}
        test = {r["family"] for r in kept if r["split"] == "test"}
        assert not train.intersection(test)
        assert all(r["part"] != r["word"] for r in kept)
        stats[domain] = dict(
            rows=len(kept),
            labels=sum(n >= 8 for n in freq.values()),
            split=dict(Counter(r["split"] for r in kept)),
            ambiguous=sum(len(v) > 1 for v in heads.values()),
            rare_excluded=len(rows) - len(kept),
            sha256=sha(file),
        )
    (RELEASE / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    build()
