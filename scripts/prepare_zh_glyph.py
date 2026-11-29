"""Data for E4 of references/ilm_etymology_protocol.md.

Builds the article split, the 2^23-target training stream and the 2^18-target
test stream from Chinese Wikipedia, the event space Omega (all CJK Unified
Ideographs plus every other training character plus OTHER), one 32x32 glyph
per character of Omega rendered with Noto Sans CJK SC, Kangxi radicals
(Unihan kRSUnicode) and first-level IDS components (cjkvi-ids) for scoring and
for the symbolic arm. Writes data/zh_glyph/* and the receipt
references/evidence/e4_zh/data.json.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/zh"
OUT = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e4_zh"
SHARD = RAW / "zhwiki_20231101_train_0000.parquet"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FONT_INDEX = 2  # Noto Sans CJK SC
N_TRAIN = 2 ** 23
N_TEST = 2 ** 18
CELL = 32
CJK = range(0x4E00, 0xA000)
OPS2 = set("⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻")
OPS3 = set("⿲⿳")
OTHER = "￼"  # object replacement character stands for OTHER


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_test(article_id):
    return int(hashlib.sha256(f"e4/{article_id}".encode()).hexdigest()[:8], 16) % 100 == 0


def streams():
    train, test, test_art = [], [], []
    n_tr = n_te = 0
    n_art = [0, 0]
    pf = pq.ParquetFile(SHARD)
    for batch in pf.iter_batches(batch_size=256, columns=["id", "text"]):
        for r in batch.to_pylist():
            t = r["text"] + "\n"
            if is_test(r["id"]):
                if n_te < N_TEST + 1:
                    test.append(t)
                    test_art.extend([n_art[1]] * len(t))
                    n_te += len(t)
                    n_art[1] += 1
            elif n_tr < N_TRAIN + 1:
                train.append(t)
                n_tr += len(t)
                n_art[0] += 1
            if n_tr > N_TRAIN and n_te > N_TEST:
                tr = "".join(train)[: N_TRAIN + 1]
                te = "".join(test)[: N_TEST + 1]
                return tr, te, np.array(test_art[: N_TEST + 1], np.int32), n_art
    raise SystemExit("shard too small")


def parse_ids(s):
    """First-level children of an IDS string (operator, [children strings])."""
    pos = 0

    def node():
        nonlocal pos
        ch = s[pos]
        if ch in OPS2 or ch in OPS3:
            pos += 1
            kids = [node() for _ in range(3 if ch in OPS3 else 2)]
            return ch + "".join(kids)
        if ch == "{":
            j = s.index("}", pos)
            tok = s[pos : j + 1]
            pos = j + 1
            return tok
        if ch == "&":
            j = s.index(";", pos)
            tok = s[pos : j + 1]
            pos = j + 1
            return tok
        pos += 1
        return ch

    if not s or (s[0] not in OPS2 and s[0] not in OPS3):
        return None, [s]
    op = s[0]
    pos = 1
    kids = [node() for _ in range(3 if op in OPS3 else 2)]
    return op, kids


def leaves(sub):
    """Components of a nested child: its non-operator characters/tokens."""
    return [t for t in re.findall(r"\{[^}]*\}|&[^;]*;|.", sub) if t not in OPS2 and t not in OPS3]


def load_ids():
    out = {}
    for line in (RAW / "ids.txt").read_text(encoding="utf-8").splitlines():
        if not line.startswith("U+"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ch, ids = parts[1], re.sub(r"\[[^\]]*\]", "", parts[2])
        op, kids = parse_ids(ids)
        if op is None:
            out[ch] = (None, [ch])
            continue
        comps = []
        for k in kids:
            comps.extend([k] if len(leaves(k)) == 1 else leaves(k))
        out[ch] = (op, comps)
    return out


def load_radicals():
    rad = {}
    for line in (RAW / "unihan/Unihan_IRGSources.txt").read_text(encoding="utf-8").splitlines():
        if "\tkRSUnicode\t" not in line:
            continue
        cp, _, val = line.split("\t")
        r = val.split()[0].split(".")[0].rstrip("'").rstrip("\"")
        rad[chr(int(cp[2:], 16))] = int(r)
    return rad


def render(chars):
    font = ImageFont.truetype(str(FONT), 28, index=FONT_INDEX)
    missing = None
    imgs = np.zeros((len(chars), CELL, CELL), np.uint8)
    for i, c in enumerate(chars):
        im = Image.new("L", (CELL, CELL), 0)
        d = ImageDraw.Draw(im)
        if c == "\n":
            d.line([(4, 26), (27, 26)], fill=255, width=2)
            d.line([(27, 26), (27, 8)], fill=255, width=2)
        elif c == OTHER:
            d.rectangle([5, 5, 26, 26], outline=255, width=2)
        elif c.strip() == "":
            pass
        else:
            l, t, r, b = d.textbbox((0, 0), c, font=font)
            d.text(((CELL - (r - l)) / 2 - l, (CELL - (b - t)) / 2 - t), c, font=font, fill=255)
        imgs[i] = np.asarray(im)
    # the font's missing-glyph shape, rendered from a code point it lacks
    im = Image.new("L", (CELL, CELL), 0)
    d = ImageDraw.Draw(im)
    l, t, r, b = d.textbbox((0, 0), "\U0010FFFD", font=font)
    d.text(((CELL - (r - l)) / 2 - l, (CELL - (b - t)) / 2 - t), "\U0010FFFD", font=font, fill=255)
    missing = np.asarray(im)
    is_missing = np.array([np.array_equal(x, missing) for x in imgs])
    return imgs, is_missing


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    tr, te, te_art, n_art = streams()
    counts = Counter(tr)
    other_chars = sorted(c for c in counts if ord(c) not in CJK)
    omega = [OTHER] + [chr(u) for u in CJK] + other_chars
    index = {c: i for i, c in enumerate(omega)}
    train_ids = np.array([index[c] for c in tr], np.int32)
    test_ids = np.array([index.get(c, 0) for c in te], np.int32)
    cnt = np.zeros(len(omega), np.int64)
    for c, n in counts.items():
        cnt[index[c]] = n
    imgs, is_missing = render(omega)
    ids = load_ids()
    rad = load_radicals()
    radical = np.array([rad.get(c, 0) for c in omega], np.int16)
    ops, comps = [], []
    for c in omega:
        op, cs = ids.get(c, (None, [c]))
        ops.append(op or "")
        comps.append(cs)
    np.save(OUT / "train.npy", train_ids)
    np.save(OUT / "test.npy", test_ids)
    np.save(OUT / "test_article.npy", te_art)
    np.save(OUT / "glyphs.npy", imgs)
    np.save(OUT / "counts.npy", cnt)
    np.save(OUT / "radical.npy", radical)
    (OUT / "omega.json").write_text(json.dumps(dict(omega=omega, ops=ops, comps=comps), ensure_ascii=False))
    seen = cnt > 0
    te_cnt = cnt[test_ids[1:]]
    receipt = dict(
        shard=str(SHARD.relative_to(ROOT)), shard_sha256=sha256_file(SHARD),
        ids_sha256=sha256_file(RAW / "ids.txt"), unihan_zip_sha256=sha256_file(RAW / "Unihan.zip"),
        font=str(FONT), font_sha256=sha256_file(FONT), font_index=FONT_INDEX, font_name="Noto Sans CJK SC Regular",
        train_chars=len(tr), test_chars=len(te), train_articles=n_art[0], test_articles=n_art[1],
        omega=len(omega), cjk_block=len(CJK), other_train_chars=len(other_chars),
        seen_in_train=int(seen.sum()), unseen_in_omega=int((~seen).sum()),
        missing_glyph_chars=int(is_missing.sum()), missing_glyph_seen=int((is_missing & seen).sum()),
        test_other_targets=int((test_ids[1:] == 0).sum()),
        test_target_bins={b: int(m.sum()) for b, m in (
            ("0", te_cnt == 0), ("1-9", (te_cnt >= 1) & (te_cnt < 10)), ("10-99", (te_cnt >= 10) & (te_cnt < 100)),
            ("100-999", (te_cnt >= 100) & (te_cnt < 1000)), (">=1000", te_cnt >= 1000))},
        cjk_with_radical=int((radical[1:1 + len(CJK)] > 0).sum()),
        cjk_with_ids=int(sum(1 for c in omega[1:1 + len(CJK)] if c in ids)),
        hashes=dict(train=hashlib.sha256(train_ids.tobytes()).hexdigest(),
                    test=hashlib.sha256(test_ids.tobytes()).hexdigest(),
                    glyphs=hashlib.sha256(imgs.tobytes()).hexdigest()),
    )
    (EVID / "data.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
