"""Validate the ILM-Etym dataset and write its manifest and the lineage index.

Checks every file loads, counts records, decodes every glyph bitmap, and records
bytes and SHA-256 per file with its licence. Writes datasets/ilm_etym/MANIFEST.json
and datasets/ilm_etym/zh/lineage.tsv.

Usage: python3 scripts/etym/validate.py
"""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2] / "datasets/ilm_etym"
LICENCE = [("origin_reasons/", "CC BY-SA 4.0 (Wiktionary and project annotations)"),
           ("origin_sentences/", "CC BY-SA 4.0 (Wiktionary and project annotations)"),
           ("origin_revisions/", "CC BY-SA 4.0 (Wikipedia via WikiSplit, project annotations)"),
           ("pictured_parts/en.jsonl.gz", "CC BY-SA 4.0 (English Wiktionary via Wiktextract)"), ("pictured_parts/zh.jsonl.gz", "Apache-2.0 (shuowen.org data); classical text public domain"), ("zh/unihan", "Unicode License v3"), ("zh/ids", "GPL-2.0 (cjkvi-ids, from CHISE)"), ("zh/makemeahanzi", "LGPL-3.0-or-later"),
           ("zh/usage_lexicon_extra", "CC BY-SA 4.0 (English Wiktionary via Kaikki/Wiktextract)"), ("zh/wiktionary", "CC BY-SA 4.0 (Wiktionary via Wiktextract)"), ("zh/shuowen", "Apache-2.0 (shuowen.org data); the text itself is public domain"),
           ("zh/oracle_corpus", "CC BY 4.0 (OBIMD)"), ("zh/", "CC BY 4.0 (derived statistics, this project)"),
           ("glyphs/evobc", "CC BY-NC-SA 4.0 (EVOBC)"), ("glyphs/obimd", "CC BY 4.0 (OBIMD)"), ("glyphs/regular_strokes", "Arphic Public License"),
           ("glyphs/", "CC BY 4.0 (this project)"), ("en/", "CC BY-SA 4.0 (Wiktionary via Wiktextract)"), ("egy/", "CC BY-SA 4.0 (Thesaurus Linguae Aegyptiae)"),
           ("sux/", "CC BY 4.0 (SumTablets)"), ("", "CC BY 4.0 (this project)")]
STAGE_RANK = {"oracle": 1, "bronze": 2, "spring_autumn": 3, "warring_states": 4, "seal": 5, "clerical": 6}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def records(path):
    if path.suffix == ".parquet":
        return pq.ParquetFile(path).metadata.num_rows
    if path.name.endswith(".jsonl.gz") or path.name.endswith(".tsv.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            n = 0
            for line in f:
                if path.name.endswith(".jsonl.gz"):
                    json.loads(line)
                n += 1
            return n
    if path.suffix == ".tsv":
        return sum(1 for _ in open(path, encoding="utf-8")) - 1
    if path.suffix == ".json":
        json.loads(path.read_text(encoding="utf-8"))
    return None


def main():
    problems, lineage, ink = [], Counter(), {}
    for path in sorted((ROOT / "glyphs").glob("*.parquet")):
        t = pq.read_table(path, columns=["char", "stage", "stage_rank", "bits"])
        d = t.to_pydict()
        bits = np.unpackbits(np.frombuffer(b"".join(d["bits"]), np.uint8).reshape(len(d["bits"]), 512), axis=1)
        frac = bits.mean(1)
        ink[path.name] = dict(glyphs=len(frac), mean_ink=round(float(frac.mean()), 4), min_ink=round(float(frac.min()), 4),
                              max_ink=round(float(frac.max()), 4), over_half_ink=int((frac > 0.5).sum()))
        if (bits.sum(1) < 4).any():
            problems.append(f"{path.name}: empty glyphs")
        if any(STAGE_RANK[s] != r for s, r in zip(d["stage"], d["stage_rank"])):
            problems.append(f"{path.name}: stage rank mismatch")
        store = path.stem.split("_")[0]
        for c, s in zip(d["char"], d["stage"]):
            if c:
                lineage[(c, s, store)] += 1
    with open(ROOT / "zh/lineage.tsv", "w", encoding="utf-8") as f:
        f.write("char\tstage\tstore\timages\tstage_rank\n")
        for (c, s, store), n in sorted(lineage.items(), key=lambda kv: (kv[0][0], STAGE_RANK[kv[0][1]], kv[0][2])):
            f.write(f"{c}\t{s}\t{store}\t{n}\t{STAGE_RANK[s]}\n")
    files = {}
    for path in sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name != "MANIFEST.json"):
        rel = path.relative_to(ROOT).as_posix()
        try:
            n = records(path)
        except Exception as e:  # a file that does not load is a failed validation
            problems.append(f"{rel}: {type(e).__name__}: {e}")
            n = None
        files[rel] = dict(bytes=path.stat().st_size, sha256=sha(path), records=n, licence=next(v for k, v in LICENCE if rel.startswith(k)))
    chars = {c for c, _, _ in lineage}
    per_char = Counter(c for c, _, _ in {(c, s) + ("",) for c, s, _ in lineage})
    manifest = dict(name="ILM-Etym", version="0.2.1", built="2026-12-04", files=files, total_bytes=sum(v["bytes"] for v in files.values()),
                    glyph_checks=ink, characters_with_historical_images=len(chars),
                    characters_by_number_of_stages=dict(sorted(Counter(per_char.values()).items())), problems=problems)
    (ROOT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(files=len(files), total_mb=round(manifest["total_bytes"] / 2 ** 20, 1), glyph_checks=ink,
                          stages=manifest["characters_by_number_of_stages"], problems=problems), ensure_ascii=False))


if __name__ == "__main__":
    main()
