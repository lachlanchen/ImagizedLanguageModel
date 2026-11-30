"""Fetch the pinned open sources of the ILM-Etym dataset into data/etym/raw.

Serial, resumable, one connection at a time. Every file gets a receipt
(url, bytes, sha256, licence, retrieval time) in datasets/ilm_etym/sources.json.
Nothing here touches a site that asks not to be crawled: hanziyuan.net states
that its content is protected from crawlers and is not fetched.

Usage: python3 scripts/etym/fetch_sources.py [group ...]
"""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/etym/raw"
RECEIPT = ROOT / "datasets/ilm_etym/sources.json"
GH = "https://raw.githubusercontent.com"
HF = "https://huggingface.co/datasets"
KAIKKI = "https://kaikki.org/dictionary"

# group -> [(local name, url, licence, what it is)]
SOURCES = {
    "unicode": [
        ("Unihan.zip", "https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip", "Unicode-3.0",
         "Unihan database: radicals, strokes, readings, definitions, variants"),
        ("ids.txt", f"{GH}/cjkvi/cjkvi-ids/master/ids.txt", "GPL-2.0 (derived from CHISE IDS)",
         "Ideographic description sequences"),
    ],
    "hanzi": [
        ("makemeahanzi_dictionary.txt", f"{GH}/skishore/makemeahanzi/master/dictionary.txt", "LGPL-3.0-or-later",
         "Decomposition, etymology type, semantic and phonetic component for 9,574 characters"),
        ("makemeahanzi_graphics.txt", f"{GH}/skishore/makemeahanzi/master/graphics.txt", "Arphic Public License",
         "Stroke outlines and medians in stroke order (Arphic PL KaitiM GB, Arphic PL UKai)"),
        ("swjz.xml", f"{GH}/cjkvi/cjkvi-dict/master/swjz.xml", "GPL-2.0", "Shuowen Jiezi Zhu (Duan Yucai), XML"),
        ("hanzi_structure_open.jsonl", f"{HF}/chinese-babylm-org/hanzi-structure/resolve/main/hanzi_structure_open.jsonl",
         "see dataset page", "Structure labels for common characters"),
    ],
    "wiktionary_zh": [
        ("kaikki_zh_character.jsonl", f"{KAIKKI}/Chinese/pos-character/kaikki.org-dictionary-Chinese-by-pos-character.jsonl",
         "CC BY-SA 4.0 and GFDL (Wiktionary via Wiktextract)", "Chinese character entries with glyph-origin templates"),
    ],
    "egyptian": [
        ("tla_earlier_egyptian.jsonl", f"{HF}/thesaurus-linguae-aegyptiae/tla-Earlier_Egyptian_original-v18-premium/resolve/main/train.jsonl",
         "CC BY-SA 4.0", "Thesaurus Linguae Aegyptiae: Earlier Egyptian sentences with Unicode hieroglyphs"),
        ("tla_late_egyptian.jsonl", f"{HF}/thesaurus-linguae-aegyptiae/tla-late_egyptian-v19-premium/resolve/main/train.jsonl",
         "CC BY-SA 4.0", "Thesaurus Linguae Aegyptiae: Late Egyptian sentences"),
        ("tla_demotic.jsonl", f"{HF}/thesaurus-linguae-aegyptiae/tla-demotic-v18-premium/resolve/main/train.jsonl",
         "CC BY-SA 4.0", "Thesaurus Linguae Aegyptiae: Demotic sentences"),
    ],
    "oracle": [
        ("obimd_data.json", f"{HF}/KLOBIP/OBIMD/resolve/main/data.json", "CC BY 4.0",
         "Oracle Bone Inscriptions Multi-modal Dataset: per-piece character annotations"),
        ("obimd_main_character.json", f"{HF}/KLOBIP/OBIMD/resolve/main/Hierarchical%20Character%20Metadata%20Supplement/Main-character.json",
         "CC BY 4.0", "OBIMD main-character table"),
        ("obimd_facsimile.zip", f"{HF}/KLOBIP/OBIMD/resolve/main/facsimile.zip", "CC BY 4.0", "OBIMD facsimiles (hand copies)"),
    ],
    "etymology_graph": [
        ("etymology_atlas.parquet", f"{HF}/lukeslp/etymology-atlas/resolve/main/etymologies.parquet", "CC BY-SA 3.0",
         "Cross-language etymological relations (Etymological Wordnet lineage)"),
        ("etymology_atlas_cognates.parquet", f"{HF}/lukeslp/etymology-atlas/resolve/main/cognate_sets.parquet", "CC BY-SA 3.0", "Cognate sets"),
        ("etymology_atlas_languages.parquet", f"{HF}/lukeslp/etymology-atlas/resolve/main/languages.parquet", "CC BY-SA 3.0", "Language table"),
    ],
    "wiktionary_en": [
        ("kaikki_en.jsonl", f"{KAIKKI}/English/kaikki.org-dictionary-English.jsonl",
         "CC BY-SA 4.0 and GFDL (Wiktionary via Wiktextract)", "English entries with etymology templates"),
    ],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(groups):
    RAW.mkdir(parents=True, exist_ok=True)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    receipts = json.loads(RECEIPT.read_text()) if RECEIPT.exists() else {}
    for group in groups or SOURCES:
        for name, url, licence, what in SOURCES[group]:
            dest = RAW / name
            if name in receipts and dest.exists() and dest.stat().st_size == receipts[name]["bytes"]:
                print("have ", name, flush=True)
                continue
            for attempt in range(4):
                code = subprocess.call(["curl", "-sS", "-L", "--fail", "-C", "-", "--retry", "2", "-m", "3600", "-o", str(dest), url])
                if code == 0:
                    break
                time.sleep(2 ** (attempt + 1))
            else:
                print("FAIL ", name, flush=True)
                continue
            receipts[name] = dict(group=group, url=url, licence=licence, description=what, bytes=dest.stat().st_size,
                                  sha256=sha256(dest), retrieved=time.strftime("%Y-%m-%d", time.gmtime()))
            RECEIPT.write_text(json.dumps(receipts, indent=1, ensure_ascii=False) + "\n")
            print("done ", name, receipts[name]["bytes"], flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main(sys.argv[1:])
