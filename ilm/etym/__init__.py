"""Loader for the ILM-Etym dataset (datasets/ilm_etym).

    from ilm import etym
    c = etym.characters()["明"]            # joined record: radical, components, formation, Shuowen, stages
    g = etym.glyphs(char="馬")              # every historical image of one character, oldest stage first
    g["bits"].shape                         # (n, 64, 64) uint8, ink = 1
    for stage, images in etym.lineage("馬").items(): ...

Each source keeps its own file and licence; `characters()` joins them in memory.
"""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "datasets/ilm_etym"
STAGE_ORDER = ["oracle", "bronze", "spring_autumn", "warring_states", "seal", "clerical", "regular", "simplified"]


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@lru_cache(maxsize=None)
def characters(root=ROOT):
    """char -> joined record from the per-source files."""
    zh = Path(root) / "zh"
    out = {r["char"]: dict(r) for r in read_jsonl(zh / "unihan.jsonl.gz")}
    with gzip.open(zh / "ids.tsv.gz", "rt", encoding="utf-8") as f:
        for line in f:
            c, *seqs = line.rstrip("\n").split("\t")
            out.setdefault(c, dict(char=c))["ids"] = seqs
    for name, key in (("makemeahanzi.jsonl.gz", "makemeahanzi"), ("wiktionary_glyph_origin.jsonl.gz", "wiktionary")):
        for r in read_jsonl(zh / name):
            out.setdefault(r["char"], dict(char=r["char"]))[key] = {k: v for k, v in r.items() if k != "char"}
    for r in read_jsonl(zh / "shuowen.jsonl.gz"):
        out.setdefault(r["char"], dict(char=r["char"])).setdefault("shuowen", []).append({k: v for k, v in r.items() if k != "char"})
    with open(zh / "lineage.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            c, stage, store, n, _ = line.rstrip("\n").split("\t")
            out.setdefault(c, dict(char=c)).setdefault("stages", {}).setdefault(stage, {})[store] = int(n)
    return out


def unpack(column):
    """Parquet 'bits' column -> (n, 64, 64) uint8 array with ink = 1."""
    buf = np.frombuffer(b"".join(column), np.uint8).reshape(len(column), 512)
    return np.unpackbits(buf, axis=1).reshape(len(column), 64, 64)


def glyphs(char=None, stage=None, store=None, root=ROOT):
    """Historical glyph images as a dict of columns; 'bits' is (n, 64, 64) uint8.
    Rows are ordered by stage (oldest first), then by store and file order."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    tables = []
    for path in sorted((Path(root) / "glyphs").glob("*.parquet")):
        name = path.stem
        if store and not name.startswith(store):
            continue
        if stage and name.startswith("evobc_") and name != f"evobc_{stage}":
            continue
        if stage and name.startswith("obimd") and stage != "oracle":
            continue
        t = pq.read_table(path, columns=["glyph_id", "char", "stage", "stage_rank", "source", "bits"],
                          filters=[("char", "=", char)] if char else None)
        tables.append(t)
    t = pa.concat_tables(tables).sort_by([("stage_rank", "ascending")]) if tables else None
    if t is None or t.num_rows == 0:
        return dict(glyph_id=[], char=[], stage=[], source=[], bits=np.zeros((0, 64, 64), np.uint8))
    d = t.to_pydict()
    return dict(glyph_id=d["glyph_id"], char=d["char"], stage=d["stage"], source=d["source"], bits=unpack(d["bits"]))


def lineage(char, root=ROOT):
    """stage -> (n, 64, 64) images of one character, in chronological order."""
    g = glyphs(char=char, root=root)
    stages = np.array(g["stage"])
    return {s: g["bits"][stages == s] for s in STAGE_ORDER if (stages == s).any()}


def english_words(root=ROOT):
    return read_jsonl(Path(root) / "en/words.jsonl.gz")
