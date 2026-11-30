"""Historical glyph store of the ILM-Etym dataset.

A historical glyph has no code point of its own, so it is stored as ink:
a 64x64 one-bit bitmap (512 bytes before compression), in Parquet, with the
character it writes, its stage and where it came from. A modern glyph is fully
determined by (code point, font) and is rendered when needed; fonts.json names
the fonts. Regular-script stroke order is vector data and is stored as text.

  evobc_{stage}.parquet   EVOBC, six stages (CC BY-NC-SA 4.0)
  obimd_oracle.parquet    OBIMD oracle-bone hand copies, in reading order (CC BY 4.0)
  regular_strokes.jsonl.gz  stroke outlines and medians (Arphic Public License)
  ../zh/oracle_corpus.jsonl.gz  the oracle-bone inscriptions as sign sequences

Decode one glyph:  np.unpackbits(np.frombuffer(bits, np.uint8)).reshape(64, 64)

Usage: python3 scripts/etym/build_glyphs.py [evobc] [obimd] [strokes] [fonts]
"""

import gzip
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/etym/raw"
EVOBC = ROOT / "data/raw/evobc/Data-EN"
OUT = ROOT / "datasets/ilm_etym/glyphs"
ZH = ROOT / "datasets/ilm_etym/zh"
SIZE, INNER = 64, 60
STAGE = {0: "oracle", 1: "bronze", 2: "seal", 3: "spring_autumn", 4: "warring_states", 5: "clerical"}
RANK = {"oracle": 1, "bronze": 2, "spring_autumn": 3, "warring_states": 4, "seal": 5, "clerical": 6}


def bits_of(g):
    """Grey image (ink of either polarity) -> 64x64 one-bit ink, packed. The rule is
    the one registered for E17 (scripts/prepare_evobc.py), at twice the resolution:
    polarity from the border, contrast stretch, crop to the ink, flip when the crop
    is mostly ink (a rubbing with a paper margin), pad to a square, resize, threshold."""
    g = np.asarray(g, np.float32)
    if g.size == 0:
        return None
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    ink = g if np.median(border) < 128 else 255 - g
    lo, hi = np.percentile(ink, 5), np.percentile(ink, 99.5)
    ink = np.clip((ink - lo) / max(hi - lo, 1.0), 0, 1)
    mask = ink > 0.5
    if mask.sum() >= 4:
        ys, xs = np.nonzero(mask)
        ink = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if (ink > 0.5).mean() > 0.5:
        ink = 1.0 - ink
        mask = ink > 0.5
        if mask.sum() >= 4:
            ys, xs = np.nonzero(mask)
            ink = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = ink.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.float32)
    sq[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = ink
    small = np.asarray(Image.fromarray((sq * 255).astype(np.uint8)).resize((INNER, INNER), Image.BILINEAR))
    out = np.zeros((SIZE, SIZE), bool)
    off = (SIZE - INNER) // 2
    out[off : off + INNER, off : off + INNER] = small >= 128
    if out.sum() < 4:
        return None
    return np.packbits(out).tobytes()


def evobc_one(path):
    try:
        im = Image.open(path)
        if im.mode != "RGB":
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        return bits_of(im.convert("L"))
    except Exception:
        return None


def write(path, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path, compression="zstd", compression_level=19, use_dictionary=["char", "stage", "source"])


def evobc(stats):
    lst = json.loads((EVOBC / "List_of_EVOBC.json").read_text(encoding="utf-8"))
    rows = []
    for e in lst:
        for i in e["images"]:
            rows.append((e["Character"], e["ID"], i["file"], int(i["era"]), int(i["source"])))
    with Pool(2) as pool:
        bits = pool.map(evobc_one, [str(EVOBC / "EVOBC" / r[1] / r[2]) for r in rows], chunksize=512)
    per = {}
    for stage_id, stage in STAGE.items():
        keep = [k for k, r in enumerate(rows) if r[3] == stage_id and bits[k] is not None]
        keep.sort(key=lambda k: (rows[k][0], rows[k][2]))
        write(OUT / f"evobc_{stage}.parquet", dict(
            glyph_id=[f"evobc:{rows[k][2]}" for k in keep], char=[rows[k][0] for k in keep], stage=[stage] * len(keep),
            stage_rank=pa.array([RANK[stage]] * len(keep), pa.int8()), source=[f"EVOBC source {rows[k][4]}" for k in keep],
            bits=pa.array([bits[k] for k in keep], pa.binary(SIZE * SIZE // 8))))
        per[stage] = dict(images=len(keep), characters=len({rows[k][0] for k in keep}),
                          unreadable_or_empty=sum(1 for k, r in enumerate(rows) if r[3] == stage_id and bits[k] is None),
                          bytes=(OUT / f"evobc_{stage}.parquet").stat().st_size)
    stats["evobc"] = dict(licence="CC BY-NC-SA 4.0", source="HaisuGuan/EVOBC (Data-EN.zip)",
                          zip_sha256="c241a53b4409be003d85a1ad6685a5bed64402a5d79f23d44f219d2869cb3c72", per_stage=per,
                          images=sum(p["images"] for p in per.values()))


def obimd(stats):
    data = json.loads((RAW / "obimd_data.json").read_text(encoding="utf-8"))
    main = json.loads((RAW / "obimd_main_character.json").read_text(encoding="utf-8"))
    z = zipfile.ZipFile(RAW / "obimd_facsimile.zip")
    names = set(z.namelist())
    col = {k: [] for k in ("glyph_id", "char", "stage", "stage_rank", "source", "piece", "group", "group_kind", "order", "label", "sublabel",
                           "x", "y", "w", "h", "bits")}
    corpus, lost = [], Counter()
    for piece in data:
        im = None
        if piece.get("Facsimile") in names:
            im = Image.open(io.BytesIO(z.read(piece["Facsimile"]))).convert("L")
        groups = []
        for gi, g in enumerate(piece.get("RecordUtilSentenceGroupVoList") or []):
            signs = []
            for ch in sorted(g.get("RecordUtilOracleCharVoList") or [], key=lambda c: c.get("OrderNumber", 0)):
                cp = (main.get(ch.get("Label")) or {}).get("codepoint")
                cp = cp if cp and len(cp) == 1 else None
                gid = None
                if im is not None:
                    try:
                        x, y, w, h = (int(float(v)) for v in ch["Position"].split(","))
                        b = bits_of(im.crop((x, y, x + w, y + h))) if w > 1 and h > 1 else None
                    except Exception:
                        b = None
                    if b is None:
                        lost["empty_crop"] += 1
                    else:
                        gid = f"obimd:{piece['RubbingName']}:{gi}:{ch.get('OrderNumber', 0)}"
                        for k, v in (("glyph_id", gid), ("char", cp), ("stage", "oracle"), ("stage_rank", 1), ("source", "OBIMD facsimile"),
                                     ("piece", piece["RubbingName"]), ("group", gi), ("group_kind", g.get("GroupCategory")),
                                     ("order", int(ch.get("OrderNumber", 0))), ("label", ch.get("Label")), ("sublabel", ch.get("SubLabel")),
                                     ("x", x), ("y", y), ("w", w), ("h", h), ("bits", b)):
                            col[k].append(v)
                else:
                    lost["no_image"] += 1
                signs.append(dict(label=ch.get("Label"), char=cp, glyph_id=gid))
            if signs:
                groups.append(dict(kind=g.get("GroupCategory"), signs=signs))
        if groups:
            corpus.append(dict(piece=piece["RubbingName"], groups=groups))
    col["stage_rank"] = pa.array(col["stage_rank"], pa.int8())
    col["bits"] = pa.array(col["bits"], pa.binary(SIZE * SIZE // 8))
    for k in ("group", "order", "x", "y", "w", "h"):
        col[k] = pa.array(col[k], pa.int32())
    write(OUT / "obimd_oracle.parquet", col)
    with gzip.open(ZH / "oracle_corpus.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        for row in corpus:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    signs = [s for p in corpus for g in p["groups"] for s in g["signs"]]
    stats["obimd"] = dict(licence="CC BY 4.0", source="KLOBIP/OBIMD (data.json, Main-character.json, facsimile.zip)",
                          pieces=len(corpus), groups=sum(len(p["groups"]) for p in corpus), signs=len(signs),
                          signs_with_modern_character=sum(s["char"] is not None for s in signs),
                          distinct_labels=len({s["label"] for s in signs}), distinct_modern_characters=len({s["char"] for s in signs if s["char"]}),
                          glyph_images=len(col["glyph_id"]), not_stored=dict(lost), bytes=(OUT / "obimd_oracle.parquet").stat().st_size)


def strokes(stats):
    n = 0
    with gzip.open(OUT / "regular_strokes.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        for line in (RAW / "makemeahanzi_graphics.txt").read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            f.write(json.dumps(dict(char=d["character"], strokes=d["strokes"], medians=d["medians"]), ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
    stats["regular_strokes"] = dict(licence="Arphic Public License", source="skishore/makemeahanzi graphics.txt", characters=n,
                                    coordinates="1024-unit em square, y up, origin offset as in the source (y' = 900 - y for display)",
                                    bytes=(OUT / "regular_strokes.jsonl.gz").stat().st_size)


def fonts(stats):
    found = {}
    for name, path, note in (
            ("sans (hei)", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "the modern form read by the models (face index 2, SC)"),
            ("serif (song/ming)", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", "print form; used in the serif test (E12a)")):
        p = Path(path)
        if p.exists():
            found[name] = dict(file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), licence="SIL Open Font License 1.1", note=note)
    stats["modern_fonts"] = found


def main(parts):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "stats.json"
    stats = json.loads(path.read_text()) if path.exists() else {}
    stats["format"] = dict(bitmap="64x64, one bit per pixel, ink = 1, row-major, most significant bit first (numpy packbits)",
                           inner_box="the glyph is scaled to fit 60x60 and centred", bytes_per_glyph=SIZE * SIZE // 8)
    for name, fn in (("evobc", evobc), ("obimd", obimd), ("strokes", strokes), ("fonts", fonts)):
        if not parts or name in parts:
            fn(stats)
            path.write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
            print("done", name, json.dumps(stats.get({"strokes": "regular_strokes", "fonts": "modern_fonts"}.get(name, name)), ensure_ascii=False)[:600], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
