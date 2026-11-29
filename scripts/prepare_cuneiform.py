"""E13 (references/cuneiform_protocol.md): SumTablets streams, the cuneiform
event space, Noto Sans Cuneiform glyph cells, Unicode base-sign families, and
the information-per-sign measurements (unigram entropy, modified-KN 4-gram).
Writes data/cuneiform/* and references/evidence/e13_cuneiform/{data,entropy}.json.
"""

import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilm.visual_lm.ptlm_memory import BOS, RunMemory  # noqa: E402

RAW = ROOT / "data/raw/cuneiform"
OUT = ROOT / "data/cuneiform"
EVID = ROOT / "references/evidence/e13_cuneiform"
FONT = RAW / "NotoSansCuneiform-Regular.ttf"
N_TRAIN, N_TEST, CTX, CELL = 2 ** 22, 2 ** 18, 64, 32
BLOCK = (0x12000, 0x12550)
TOKEN = re.compile(r"<[A-Za-z_]+>|.", re.S)
OTHER = "<OTHER>"
EPS = [1e-6, 1e-5, 1e-4, 1e-3]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stream(split, n):
    out = []
    for batch in pq.ParquetFile(RAW / f"sumtablets_{split}.parquet").iter_batches(batch_size=512, columns=["id", "glyphs"]):
        for r in batch.to_pylist():
            toks = TOKEN.findall(r["glyphs"] or "") + ["\n"]
            out.append((r["id"], toks))
            if sum(len(t) for _, t in out) > n:
                flat, ids = [], []
                for tid, t in out:
                    flat += t
                    ids += [tid] * len(t)
                return flat[: n + 1], ids[: n + 1]
    raise SystemExit(f"{split} too small")


def family(c):
    if len(c) != 1 or not (BLOCK[0] <= ord(c) < BLOCK[1]):
        return None
    name = unicodedata.name(c, "")
    for prefix in ("CUNEIFORM SIGN ", "CUNEIFORM NUMERIC SIGN ", "CUNEIFORM PUNCTUATION SIGN "):
        if name.startswith(prefix):
            rest = name[len(prefix):].split()
            return prefix.split()[1] + ":" + (rest[0] if rest else "")
    return None


def render(chars):
    font = ImageFont.truetype(str(FONT), 26)
    imgs = np.zeros((len(chars), CELL, CELL), np.uint8)
    for i, c in enumerate(chars):
        im = Image.new("L", (CELL, CELL), 0)
        d = ImageDraw.Draw(im)
        if len(c) == 1 and BLOCK[0] <= ord(c) < BLOCK[1]:
            l, t, r, b = d.textbbox((0, 0), c, font=font)
            w, h = r - l, b - t
            if w > CELL or h > CELL:  # wide compound signs: shrink to fit the cell
                tmp = Image.new("L", (max(w, 1) + 4, max(h, 1) + 4), 0)
                ImageDraw.Draw(tmp).text((2 - l, 2 - t), c, font=font, fill=255)
                tmp.thumbnail((CELL, CELL))
                im.paste(tmp, ((CELL - tmp.width) // 2, (CELL - tmp.height) // 2))
            else:
                d.text(((CELL - w) / 2 - l, (CELL - h) / 2 - t), c, font=font, fill=255)
        elif c == "\n":
            d.line([(4, 26), (27, 26)], fill=255, width=2)
            d.line([(27, 26), (27, 8)], fill=255, width=2)
        else:  # structural tokens and other symbols: a distinct fixed mark per symbol
            k = int(hashlib.sha256(c.encode()).hexdigest()[:6], 16)
            for bit in range(16):
                if (k >> bit) & 1:
                    x, y = 4 + (bit % 4) * 6, 4 + (bit // 4) * 6
                    d.rectangle([x, y, x + 4, y + 4], fill=255)
        imgs[i] = np.asarray(im)
    return imgs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    tr, _ = stream("train", N_TRAIN)
    dv, _ = stream("validation", N_TEST)
    te, te_ids = stream("test", N_TEST)
    counts = Counter(tr)
    block = [chr(u) for u in range(*BLOCK) if unicodedata.name(chr(u), "")]
    others = sorted(c for c in counts if c not in set(block))
    omega = [OTHER] + block + others
    index = {c: i for i, c in enumerate(omega)}
    enc = lambda s: np.array([index.get(c, 0) for c in s], np.int32)
    train_ids, dev_ids, test_ids = enc(tr), enc(dv), enc(te)
    _, art = np.unique(np.array(te_ids), return_inverse=True)
    cnt = np.zeros(len(omega), np.int64)
    for c, n in counts.items():
        cnt[index[c]] = n
    glyphs = render(omega)
    fams = [family(c) for c in omega]
    fam_ids = {f: i + 1 for i, f in enumerate(sorted({f for f in fams if f}))}
    fam = np.array([fam_ids.get(f, 0) if f else 0 for f in fams], np.int32)
    np.save(OUT / "train.npy", train_ids)
    np.save(OUT / "dev.npy", dev_ids)
    np.save(OUT / "test.npy", test_ids)
    np.save(OUT / "test_article.npy", art.astype(np.int32))
    np.save(OUT / "glyphs.npy", glyphs)
    np.save(OUT / "counts.npy", cnt)
    np.save(OUT / "family.npy", fam)
    np.save(OUT / "radical.npy", np.zeros(len(omega), np.int16))  # E4 radical scoring does not apply
    (OUT / "omega.json").write_text(json.dumps(dict(omega=omega, ops=[""] * len(omega), comps=[[c] for c in omega]), ensure_ascii=False))
    # information per sign
    signs = np.array([c for c in tr if len(c) == 1 and BLOCK[0] <= ord(c) < BLOCK[1]])
    sc = Counter(signs.tolist())
    p = np.array(list(sc.values()), float)
    p /= p.sum()
    h1 = float(-(p * np.log2(p)).sum())
    pall = np.array(list(counts.values()), float)
    pall /= pall.sum()
    mem = RunMemory.build([train_ids.astype(np.int64) + 2], len(omega) + 2).modified_kn(prune_orders=())

    def kn_bits(s, eps):
        n_win = (len(s) - 1) // CTX
        ctx, y = [], []
        for k in range(n_win):
            w = s[k * CTX : k * CTX + CTX + 1].astype(np.int64) + 2
            for j in range(1, CTX + 1):
                c = w[max(0, j - 3) : j]
                ctx.append(np.r_[np.full(3 - len(c), BOS), c])
                y.append(w[j])
        q = mem.prob(np.array(ctx), np.array(y))
        return -np.log2((1 - eps) * q + eps / len(omega))

    eps = min(EPS, key=lambda e: kn_bits(dev_ids, e).mean())
    tb = kn_bits(test_ids, eps)
    ty = test_ids[1:][: len(tb)]
    is_sign = np.array([len(omega[i]) == 1 and BLOCK[0] <= ord(omega[i]) < BLOCK[1] for i in ty])
    ent = dict(signs_in_training=len(sc), omega=len(omega), block_assigned=len(block),
               unigram_entropy_signs=h1, unigram_entropy_all_symbols=float(-(pall * np.log2(pall)).sum()),
               kn_eps=eps, kn_test_bits_all=float(tb.mean()), kn_test_bits_signs=float(tb[is_sign].mean()),
               share_signs_in_test=float(is_sign.mean()), log2_inventory=math.log2(len(sc)),
               families=len(fam_ids), signs_with_family=int((fam > 0).sum()))
    rec = dict(protocol="references/cuneiform_protocol.md",
               sha256={f.name: sha(f) for f in sorted(RAW.iterdir()) if f.is_file()},
               train=len(tr), dev=len(dv), test=len(te), test_tablets=int(art.max() + 1),
               seen_in_train=int((cnt > 0).sum()), unseen_in_omega=int((cnt == 0).sum()))
    (EVID / "data.json").write_text(json.dumps(rec, indent=1) + "\n")
    (EVID / "entropy.json").write_text(json.dumps(ent, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    print(json.dumps(ent, indent=1))


if __name__ == "__main__":
    main()
