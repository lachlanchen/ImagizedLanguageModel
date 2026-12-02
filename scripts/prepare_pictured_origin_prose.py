"""Join source-authored prose and structured etymologies and split by connected donor families."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

from scripts.etym.dictionary_parts import CORPUS, ROOT, coverage, read_json, sha
from scripts.train_dictionary_parts import write_json

override = os.environ.get("ILM_ORIGIN_PROSE_DIR")
base = Path(override).expanduser().resolve() if override else None
WORK = base / "private" if base else ROOT / "artifacts/pictured_origin_prose_v1"
OUT = (
    base / "results" if base else ROOT / "references/evidence/pictured_origin_prose_v1"
)
MODEL = base / "models" if base else ROOT / "models/pictured_origin_prose"
SEED = 261210
KEYS = ("earlier form", "source language", "relationship", "gloss")


def normalized(s):
    return unicodedata.normalize("NFKC", s).strip().casefold()


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def mentions(text, part):
    return list(re.finditer(r"(?<!\w)" + re.escape(part) + r"(?!\w)", text))


def main():
    receipt = OUT / "data.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    src = CORPUS / "en"
    with (src / "languages.tsv").open() as f:
        names = {r["code"]: r["name"] for r in csv.DictReader(f, delimiter="\t")}
    forms = coverage(0, False)

    def supported(t):
        return all(ord(c) in forms and c.isprintable() for c in t)

    data = {}
    for r in read_json(src / "words.jsonl.gz"):
        h = r["word"]
        if not re.fullmatch(r"[A-Za-z][- A-Za-z']{1,30}", h) or not r.get("ancestry"):
            continue
        ancestor = r["ancestry"][0]
        a, lang = ancestor.get("term", "").strip(), names.get(ancestor.get("lang"))
        if not lang or not 2 <= len(a) <= 36 or not supported(a + lang):
            continue
        if (
            normalized(h) in (normalized(a), normalized(lang))
            or normalized(a) in normalized(lang)
            or normalized(lang) in normalized(a)
        ):
            continue
        rel = ancestor.get("relation", "").strip()
        gloss = ancestor.get("gloss", "").strip()
        if not rel or not supported(rel):
            continue
        if len(gloss) > 60 or not supported(gloss):
            gloss = ""
        data[h, r.get("etymology_number")] = (a, lang, rel, gloss)
    eligible = defaultdict(list)
    for r in read_json(src / "etymology_text_00.jsonl.gz"):
        h = r["word"]
        facts = data.get((h, r.get("etymology_number")))
        if not facts:
            continue
        lines = r["text"].strip().splitlines()
        if not lines:
            continue
        sentence = re.split(r"(?<=[.!?])\s+", lines[0], maxsplit=1)[0].strip()
        if not 10 <= len(sentence) <= 112 or not supported(sentence):
            continue
        spans = [mentions(sentence, s) for s in facts[:2]]
        if any(len(g) != 1 for g in spans):
            continue
        a, b = sorted(g[0].span() for g in spans)
        if a[1] > b[0]:
            continue
        eligible[normalized(h)].append(
            dict(
                head=h, etymology=r.get("etymology_number"), values=facts, text=sentence
            )
        )
    # Reject heads with multiple distinct eligible entries; one page then denotes one sourced sense.
    rows = [group[0] for group in eligible.values() if len(group) == 1]
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    for r in rows:
        union(normalized(r["head"]), normalized(r["values"][0]))
        union(normalized(r["head"]), "sentence/" + normalized(r["text"]))
    sets = defaultdict(list)
    for r in rows:
        family = find(normalized(r["head"]))
        r["family"] = family
        bucket = int(digest("pictured-origin-split|" + family)[:8], 16) % 20
        sets["held" if bucket < 2 else "train"].append(r)
    summary = {}
    for name, items in sets.items():
        items.sort(key=lambda r: digest("pictured-origin-order|" + r["head"]))
        dest = WORK / (name + ".jsonl.gz")
        with gzip.open(dest, "wt") as f:
            for row in items:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[name] = dict(
            entries=len(items),
            families=len({v["family"] for v in items}),
            distinct_sentences=len({v["text"] for v in items}),
            relations=dict(Counter(v["values"][2] for v in items)),
            sha256=sha(dest),
        )
    for attr in ("family", "text"):
        assert {r[attr] for r in sets["train"]}.isdisjoint(
            r[attr] for r in sets["held"]
        )
    left = {normalized(v) for r in sets["train"] for v in (r["head"], r["values"][0])}
    assert left.isdisjoint(
        normalized(v) for r in sets["held"] for v in (r["head"], r["values"][0])
    )
    write_json(
        receipt,
        dict(
            splits=summary,
            source={
                k: sha(src / k)
                for k in (
                    "words.jsonl.gz",
                    "etymology_text_00.jsonl.gz",
                    "languages.tsv",
                )
            },
            evaluation=min(240, len(sets["held"])),
            licence="English Wiktionary, CC BY-SA 4.0",
        ),
    )
    print({k: v["entries"] for k, v in summary.items()})


if __name__ == "__main__":
    main()
