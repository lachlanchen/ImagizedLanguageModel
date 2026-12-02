"""Prepare family-held optical triples and dictionary windows without copying book data into Git."""

from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from pathlib import Path

import numpy as np
import torch

from scripts.etym.dictionary_parts import CORPUS, ROOT, coverage, read_json, sha
from scripts.train_dictionary_parts import write_json

RUN_OVERRIDE = os.environ.get("ILM_WORD_GRAPH_RUN_DIR")
RUN = Path(RUN_OVERRIDE).expanduser().resolve() if RUN_OVERRIDE else None
WORK = RUN / "data" if RUN else ROOT / "artifacts/word_graph_v1"
RESULT = RUN / "results" if RUN else ROOT / "references/evidence/word_graph_v1"
MODEL = RUN / "models" if RUN else ROOT / "models/word_graph"
SHELF = Path.home() / "Nutstore Files/Share/LLMRAG/ILM"
SEED = 261204
CACHED = ROOT / "artifacts/historical_glyph_splits_v1"
RASTERS = ROOT / "artifacts/cache/v34_historic_glyph_rasters_32.pt"
# The canonical key and the following two wordings are training inputs. The last phrasing is reserved.
PROMPTS = {
    "root": (
        "root",
        "Which root occurs here?",
        "Identify its lexical root.",
        "Name the underlying root.",
    ),
    "prefix": (
        "prefix",
        "Which prefix comes first?",
        "Write its prefix.",
        "What prefix is attached?",
    ),
    "suffix": (
        "suffix",
        "Which suffix ends this word?",
        "Write its suffix.",
        "What suffix was added?",
    ),
    "base": (
        "base",
        "What is the base word?",
        "Find the base.",
        "Which base carries this ending?",
    ),
    "free": (
        "free morpheme",
        "Which free morpheme occurs here?",
        "Give the free component.",
        "Find the independent morpheme.",
    ),
    "sense": (
        "meaning",
        "What does it mean?",
        "Give the meaning.",
        "How is it defined?",
    ),
    "root_gloss": (
        "root meaning",
        "What does the root mean?",
        "Give the root meaning.",
        "Explain the sense of its root.",
    ),
    "ancestor": (
        "ancestral form",
        "What was the ancestral form?",
        "Give the ancestor.",
        "Which earlier word did it come from?",
    ),
    "language": (
        "source language",
        "Which language did it come from?",
        "Name the source language.",
        "What language supplied the word?",
    ),
    "next": (
        "later form",
        "Which form developed from it?",
        "Write the later form.",
        "Which spelling came later?",
    ),
    "zh": (
        "Chinese translation",
        "Translate this into Chinese.",
        "How is it written in Chinese?",
        "What is its Chinese equivalent?",
    ),
    "fr": (
        "French translation",
        "Translate this into French.",
        "How is it written in French?",
        "What is its French equivalent?",
    ),
    "ja": (
        "Japanese translation",
        "Translate this into Japanese.",
        "How is it written in Japanese?",
        "What is its Japanese equivalent?",
    ),
    "sound": ("讀音", "這個字怎麼讀？", "請寫出讀音。", "它的發音是什麼？"),
    "oracle": (
        "甲骨文",
        "請寫這個字的甲骨文。",
        "找出甲骨文字形。",
        "卜辭裡的字形是哪一個？",
    ),
    "bronze": (
        "金文",
        "請寫這個字的金文。",
        "找出青銅器銘文字形。",
        "鐘鼎上的字怎麼寫？",
    ),
    "seal": ("篆書", "請寫這個字的篆書。", "找出篆文字形。", "小篆的樣子如何？"),
    "liushutong": (
        "六書通",
        "六書通怎樣寫這個字？",
        "找出六書通的字形。",
        "取出六書通所收的寫法。",
    ),
}


def norm(s):
    return unicodedata.normalize("NFKC", s).casefold().strip()


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


class Families:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        x, y = sorted((self.find(a), self.find(b)))
        self.parent[y] = x


def prepare(folder=SHELF):
    if (RESULT / "inventory.json").exists():
        raise FileExistsError(
            "Prepared run exists. Set ILM_WORD_GRAPH_RUN_DIR for a new run."
        )
    WORK.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    dbfile = folder / "knowledge-graph.sqlite3"
    bookfile = folder / "books.jsonl"
    hashes = {p.name: sha(p) for p in [dbfile, bookfile]}
    for digest in hashes.values():
        if digest not in (folder / "README.md").read_text():
            raise ValueError("Snapshot digest differs from shelf receipt")
    fam = Families()
    rows = set()
    excluded = Counter()
    glyphs = {}
    allowed = coverage(0, False)

    def valid(s):
        return (
            bool(s)
            and len(s) <= 64
            and all(ord(c) in allowed and c.isprintable() for c in s)
        )

    def add(src, w, r, t, fixed=""):
        if not valid(w) or not (t.startswith("@ink/") or valid(t)):
            excluded[src + " width or font"] += 1
            return
        if norm(w) == norm(t):
            excluded[src + " identical endpoints"] += 1
            return
        rows.add((src, w, r, t, fixed))

    with sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True) as db:
        assert db.execute("pragma quick_check").fetchone() == ("ok",)
        edges = list(db.execute("select * from training_edges order by 1,3,4"))
        morph = dict(db.execute("select entity_id,kind from morphemes"))
        translations = dict(
            db.execute("select entity_id,target_language from translations")
        )
        gloss = defaultdict(set)
        for sid, w, rel, tid, t, _ in edges:
            if rel == "has-meaning":
                gloss[sid].add(t)
        for sid, w, rel, tid, t, _ in edges:
            if rel == "has-component":
                kind = morph[tid]
                add("graph", w, kind, t)
                if kind == "root":
                    fam.join("w:" + norm(w), "root:" + norm(t).strip("-"))
                    fam.join("w:" + norm(t), "root:" + norm(t).strip("-"))
                    fam.join("w:" + norm(t).strip("-"), "root:" + norm(t).strip("-"))
                    for g in gloss[tid]:
                        add("graph", w, "root_gloss", g)
            elif rel == "has-meaning":
                add("graph", w, "sense", t)
            elif rel == "has-translation" and translations[tid] in ("fr", "ja", "zh"):
                add("graph", w, translations[tid], t)
            elif rel == "developed-into":
                add("graph", w, "next", t)
                fam.join("w:" + norm(w), "w:" + norm(t))
            else:
                excluded["graph inverse, redundant or unsupported direction"] += 1
    # Sources sharing the same explicit open base or graph root cannot cross the new split.
    with (CORPUS / "en/languages.tsv").open() as fp:
        langs = {r["code"]: r["name"] for r in csv.DictReader(fp, delimiter="\t")}
    bucket = defaultdict(list)
    for r in read_json(CORPUS / "en/words.jsonl.gz"):
        w = r["word"]
        if not re.fullmatch("[a-z]{2,24}", w):
            continue
        a = r.get("ancestry", [])
        if a and a[0].get("term") and a[0].get("lang") in langs:
            bucket["origin"].append(
                (
                    h(w + str(r["etymology_number"])),
                    w,
                    a[0]["term"],
                    langs[a[0]["lang"]],
                )
            )
        m = r.get("morphemes", [])
        if len(m) == 2 and m[0].get("kind") == "base" and m[1].get("kind") == "suffix":
            base = m[0]["form"]
            suffix = m[1]["form"]
            if base + suffix.strip("-") == w:
                bucket["parts"].append((h(w), w, base, suffix))
    for _, w, term, lang in sorted(bucket["origin"])[:4500]:
        add("wiktionary", w, "ancestor", term)
        add("wiktionary", w, "language", lang)
    for _, w, base, suffix in sorted(bucket["parts"])[:3500]:
        fam.join("w:" + norm(w), "w:" + norm(base))
        add("wiktionary", w, "base", base)
        add("wiktionary", w, "suffix", suffix)
    pixels = torch.load(RASTERS, weights_only=False, map_location="cpu")["pixels"]
    for split in ("train", "development"):
        for e in json.loads((CACHED / (split + ".json")).read_text()):
            w = e["char"]
            fixed = split + ":" + e["family_sha256"]
            f = e["fields"]
            meaning = re.fullmatch(
                r"Meaning (.+?)[.]?", f.get("original_meaning", "").strip()
            )
            if meaning:
                add("hanziyuan", w, "sense", meaning[1], fixed)
            sound = f.get("main_pronunciation", "")
            if sound and sound.lower() not in ("not exist", "not applicable"):
                add("hanziyuan", w, "sound", sound, fixed)
            for stage in ("oracle", "bronze", "seal", "liushutong"):
                g = next(
                    (
                        g
                        for g in e["glyphs"]
                        if g["stage"] == stage and "raster_index" in g
                    ),
                    None,
                )
                if not g:
                    continue
                raw = np.packbits(np.asarray(pixels[g["raster_index"]]).reshape(-1))
                if hashlib.sha256(raw.tobytes()).hexdigest() != g["raster_sha256"]:
                    raise ValueError("Broken raster binding")
                token = "@ink/" + g["raster_sha256"]
                glyphs[token] = np.unpackbits(np.bitwise_not(raw)).reshape(32, 32) * 255
                add("hanziyuan", w, stage, token, fixed)
    books = [json.loads(s) for s in bookfile.open()]
    for b in books:
        if b.get("headword"):
            fam.join("group:" + b["group_id"], "w:" + norm(b["headword"]))
            for alias in b["headword"].split(","):
                if re.fullmatch(r"[a-z][a-z-]*", norm(alias)):
                    fam.join("group:" + b["group_id"], "w:" + norm(alias))
        for s in b["sources"]:
            if s.get("entry") and s.get("book"):
                fam.join(
                    "group:" + b["group_id"],
                    "book:" + str(s["book"]) + "/" + str(s["entry"]),
                )

    def split(group):
        return (
            "development"
            if int(h("ilm-graph-v1|" + group)[:12], 16) % 5 == 0
            else "train"
        )

    triples = []
    for src, w, r, t, fixed in sorted(rows):
        group = fixed.split(":", 1)[1] if fixed else fam.find("w:" + norm(w))
        part = fixed.split(":", 1)[0] if fixed else split(group)
        triples.append(dict(src=src, head=w, rel=r, target=t, group=group, split=part))
    assigned = defaultdict(set)
    for r in triples:
        assigned[r["head"].casefold()].add(r["split"])
    # A cross-source normalized head with conflicting historical assignment is omitted.
    triples = [r for r in triples if len(assigned[r["head"].casefold()]) == 1]
    windows = defaultdict(list)
    for b in books:
        group = fam.find("group:" + b["group_id"])
        txt = " ".join(b["text"].split())
        for i in range(0, len(txt) - 10, 64):
            s = txt[i : i + 65]
            if all(ord(c) in allowed and c.isprintable() for c in s):
                windows[split(group)].append((b["book"], group, s))
    hold = {s for _, _, s in windows["development"]}
    for k, limit in [("train", 60000), ("development", 6000)]:
        unique = {}
        for source, group, s in windows[k]:
            if k == "development" or s not in hold:
                unique.setdefault(s, (source, group, s))
        windows[k] = sorted(unique.values(), key=lambda x: h(x[2]))[:limit]
    groups = {
        p: {r["group"] for r in triples if r["split"] == p}
        | {g for _, g, _ in windows[p]}
        for p in windows
    }
    assert groups["train"].isdisjoint(groups["development"])
    allglyphs = sorted(glyphs)
    np.savez_compressed(
        WORK / "historic.npz",
        keys=allglyphs,
        ink=np.stack([glyphs[s] for s in allglyphs]),
    )
    write_json(WORK / "corpus.json", dict(triples=triples, windows=windows))
    write_json(
        RESULT / "inventory.json",
        dict(
            shelf=hashes,
            eligible_edges=len(edges),
            edge_relations=dict(Counter(e[2] for e in edges)),
            books=dict(Counter(b["book"] for b in books)),
            windows={k: dict(Counter(s for s, g, t in v)) for k, v in windows.items()},
            triples=dict(Counter(r["src"] + "/" + r["split"] for r in triples)),
            exclusions=dict(excluded),
            ambiguous_heads=sum(len(s) > 1 for s in assigned.values()),
            corpus=sha(WORK / "corpus.json"),
            specimens=len(glyphs),
            groups={k: len(v) for k, v in groups.items()},
        ),
    )
    print((RESULT / "inventory.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shelf", type=Path, default=SHELF)
    prepare(p.parse_args().shelf.resolve())
