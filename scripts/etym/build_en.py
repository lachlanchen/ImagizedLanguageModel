"""English tables of the ILM-Etym dataset (open tier), from Wiktionary's structured
etymology templates as extracted by Wiktextract (kaikki.org). CC BY-SA 4.0.

  words.jsonl.gz           word -> morphemes, ancestry chain, PIE roots, cognates, doublets
  etymology_text_*.jsonl.gz  the etymology prose, in shards
  affixes.jsonl.gz         prefixes, suffixes, infixes and combining forms with glosses and ancestry
  morphemes.tsv            morpheme inventory with counts, glosses and examples
  pie_roots.tsv            Proto-Indo-European roots with their English descendants
  languages.tsv            language codes used in the ancestry chains

Usage: python3 scripts/etym/build_en.py
"""

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/etym/raw/kaikki_en.jsonl"
OUT = ROOT / "datasets/ilm_etym/en"

MORPH = {"af", "affix", "surf", "prefix", "pre", "suffix", "suf", "confix", "con", "compound", "com", "blend", "univerbation", "infix", "circumfix"}
ANCESTRY = {"inh": "inherited", "inh+": "inherited", "der": "derived", "der+": "derived", "uder": "derived", "bor": "borrowed", "bor+": "borrowed",
            "lbor": "learned borrowing", "ubor": "unadapted borrowing", "slbor": "semi-learned borrowing", "obor": "orthographic borrowing",
            "cal": "calque", "clq": "calque", "pcal": "partial calque", "psm": "phono-semantic matching", "translit": "transliteration"}
AFFIX_POS = {"prefix", "suffix", "infix", "interfix", "circumfix", "affix", "combining_form"}
TAG = re.compile(r"<[^<>]*>")
SHARD_BYTES = 38 * 2 ** 20


def clean(term):
    term = TAG.sub("", term or "").strip()
    return term.split("#")[0].strip()


def part_kind(p):
    if p.startswith("-") and p.endswith("-") and len(p) > 2:
        return "interfix"
    if p.endswith("-"):
        return "prefix"
    if p.startswith("-"):
        return "suffix"
    return "base"


def morph_of(t):
    """Morpheme list of an English-internal analysis template, or None."""
    a, name = t.get("args", {}), t["name"]
    if a.get("1") != "en":
        return None
    raw = [a.get(str(i)) for i in range(2, 10)]
    idx = [i for i, p in enumerate(raw) if p and clean(p)]
    parts = [clean(raw[i]) for i in idx]
    if len(parts) < 2 and name not in ("suffix", "suf", "prefix", "pre"):
        return None
    if not parts:
        return None
    if name in ("prefix", "pre"):
        parts = [p if p.endswith("-") else p + "-" for p in parts[:-1]] + [parts[-1]] if len(parts) > 1 else [parts[0] if parts[0].endswith("-") else parts[0] + "-"]
    elif name in ("suffix", "suf"):
        parts = [parts[0]] + [p if p.startswith("-") else "-" + p for p in parts[1:]] if len(parts) > 1 else parts
    elif name in ("confix", "con") and len(parts) >= 2:
        parts = [parts[0] if parts[0].endswith("-") else parts[0] + "-"] + parts[1:-1] + [parts[-1] if parts[-1].startswith("-") else "-" + parts[-1]]
    out = []
    for k, i in enumerate(idx[: len(parts)]):
        gloss = a.get(f"t{i + 1}") or a.get(f"gloss{i + 1}") or a.get(f"pos{i + 1}")
        item = dict(form=parts[k], kind=part_kind(parts[k]))
        if gloss:
            item["gloss"] = TAG.sub("", gloss)[:120]
        out.append(item)
    kind = {"af": "affixation", "affix": "affixation", "surf": "surface analysis", "prefix": "affixation", "pre": "affixation", "suffix": "affixation",
            "suf": "affixation", "confix": "affixation", "con": "affixation", "compound": "compound", "com": "compound", "blend": "blend",
            "univerbation": "univerbation", "infix": "affixation", "circumfix": "affixation"}[name]
    if kind == "affixation" and all(p["kind"] == "base" for p in out):
        kind = "compound"
    return kind, out


def dump(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries, affixes, texts = {}, [], []
    lang_names = defaultdict(Counter)
    stats = Counter()
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            stats["entries_read"] += 1
            d = json.loads(line)
            word, pos = d.get("word"), d.get("pos")
            if not word or len(word) > 60:
                continue
            temps = d.get("etymology_templates") or []
            text = (d.get("etymology_text") or "").strip()
            try:
                number = int(d.get("etymology_number") or 1)
            except (TypeError, ValueError):
                number = 1
            rec = dict(word=word, etymology_number=number, pos=[pos])
            for t in temps:
                name, a = t["name"], t.get("args", {})
                if name in MORPH and "morphemes" not in rec:
                    m = morph_of(t)
                    if m:
                        rec["formation"], rec["morphemes"] = m
                elif name in ANCESTRY and a.get("1") == "en" and a.get("2") and a.get("3") is not None:
                    term = clean(a.get("3"))
                    item = dict(relation=ANCESTRY[name], lang=a["2"])
                    if term and term != "-":
                        item["term"] = term
                    gloss = a.get("t") or a.get("gloss") or a.get("5")
                    if gloss:
                        item["gloss"] = TAG.sub("", gloss)[:120]
                    rec.setdefault("ancestry", []).append(item)
                    exp = t.get("expansion") or ""
                    if term and term in exp:
                        lang_names[a["2"]][exp[: exp.find(term)].strip(" *")] += 1
                elif name == "root" and a.get("1") == "en":
                    roots = [clean(a[str(i)]) for i in range(3, 9) if a.get(str(i))]
                    if roots:
                        rec.setdefault("roots", []).extend(dict(lang=a.get("2"), root=r) for r in roots)
                elif name in ("cog", "cognate") and a.get("1") and a.get("2"):
                    cg = rec.setdefault("cognates", [])
                    if len(cg) < 8:
                        item = dict(lang=a["1"], term=clean(a["2"]))
                        if a.get("t") or a.get("3"):
                            item["gloss"] = TAG.sub("", a.get("t") or a.get("3"))[:80]
                        cg.append(item)
                elif name in ("doublet", "dbt") and a.get("1") == "en":
                    rec.setdefault("doublets", []).extend(clean(a[str(i)]) for i in range(2, 8) if a.get(str(i)))
                elif name in ("clipping", "back-form", "back-formation", "abbrev", "abbreviation", "initialism", "acronym", "ellipsis") and a.get("1") == "en":
                    rec.setdefault("formation", name.replace("back-form", "back-formation").replace("back-formationation", "back-formation"))
                    if a.get("2"):
                        rec["formed_from"] = clean(a["2"])
                elif name in ("onomatopoeic", "onom"):
                    rec.setdefault("formation", "onomatopoeia")
                elif name in ("unk", "unknown", "unc", "uncertain"):
                    rec["origin_uncertain"] = True
                elif name == "etydate" and a.get("1"):
                    rec["first_attested"] = TAG.sub("", str(a["1"]))[:40]
            structured = any(k in rec for k in ("morphemes", "ancestry", "roots", "cognates", "doublets", "formation"))
            key = (word, rec["etymology_number"], text[:80])
            if pos in AFFIX_POS:
                glosses = [g for s in d.get("senses", []) for g in (s.get("glosses") or [])[:1]][:4]
                affixes.append({k: v for k, v in dict(form=word, kind=pos, glosses=glosses, ancestry=rec.get("ancestry"), roots=rec.get("roots"),
                                                      etymology_text=text or None).items() if v})
                stats["affix_entries"] += 1
            if structured:
                if key in entries:
                    if pos not in entries[key]["pos"]:
                        entries[key]["pos"].append(pos)
                else:
                    entries[key] = rec
                    if text:
                        texts.append(dict(word=word, etymology_number=rec["etymology_number"], text=text))
    words = sorted(entries.values(), key=lambda r: (r["word"].lower(), r["word"], r["etymology_number"]))
    dump(OUT / "words.jsonl.gz", words)
    dump(OUT / "affixes.jsonl.gz", sorted(affixes, key=lambda r: r["form"]))
    texts.sort(key=lambda r: (r["word"].lower(), r["word"], r["etymology_number"]))
    for old in OUT.glob("etymology_text_*.jsonl.gz"):
        old.unlink()
    shard, size, buf = 0, 0, []
    for r in texts + [None]:
        if r is None or size > SHARD_BYTES * 3.4:  # gzip takes prose to about 0.3 of its size
            if buf:
                dump(OUT / f"etymology_text_{shard:02d}.jsonl.gz", buf)
                shard, size, buf = shard + 1, 0, []
        if r is not None:
            buf.append(r)
            size += len(r["text"].encode("utf-8")) + 60
    # morpheme inventory
    inv = defaultdict(lambda: dict(n=0, gloss=Counter(), ex=[]))
    affix_gloss = {}
    for a in affixes:
        affix_gloss.setdefault(a["form"], (a.get("glosses") or [""])[0])
    for w in words:
        for p in w.get("morphemes", []):
            if w.get("formation") in ("affixation", "surface analysis", "compound"):
                t = inv[(p["form"], p["kind"])]
                t["n"] += 1
                if p.get("gloss"):
                    t["gloss"][p["gloss"]] += 1
                if len(t["ex"]) < 8:
                    t["ex"].append(w["word"])
    with open(OUT / "morphemes.tsv", "w", encoding="utf-8") as f:
        f.write("form\tkind\twords\tgloss\texamples\n")
        for (form, kind), t in sorted(inv.items(), key=lambda kv: (-kv[1]["n"], kv[0])):
            if kind == "base" and t["n"] < 3:
                continue
            gloss = (t["gloss"].most_common(1)[0][0] if t["gloss"] else affix_gloss.get(form, "")).replace("\t", " ").replace("\n", " ")[:160]
            f.write(f"{form}\t{kind}\t{t['n']}\t{gloss}\t{', '.join(t['ex'])}\n")
    roots = defaultdict(list)
    for w in words:
        for r in w.get("roots", []):
            if w["word"] not in roots[(r["lang"], r["root"])]:
                roots[(r["lang"], r["root"])].append(w["word"])
    with open(OUT / "pie_roots.tsv", "w", encoding="utf-8") as f:
        f.write("lang\troot\twords\texamples\n")
        for (lang, root), ws in sorted(roots.items(), key=lambda kv: -len(kv[1])):
            f.write(f"{lang}\t{root}\t{len(ws)}\t{', '.join(ws[:40])}\n")
    with open(OUT / "languages.tsv", "w", encoding="utf-8") as f:
        f.write("code\tname\tuses\n")
        for code, names in sorted(lang_names.items(), key=lambda kv: -sum(kv[1].values())):
            name = next((n for n, _ in names.most_common() if n and len(n) < 40), "")
            f.write(f"{code}\t{name}\t{sum(names.values())}\n")
    first = Counter(w["ancestry"][0]["lang"] for w in words if w.get("ancestry"))
    out = dict(source_entries=stats["entries_read"], word_records=len(words), distinct_words=len({w["word"] for w in words}),
               with_morphemes=sum("morphemes" in w for w in words), formation=dict(Counter(w.get("formation") or "none" for w in words).most_common(12)),
               with_ancestry=sum("ancestry" in w for w in words), with_pie_root=sum("roots" in w for w in words),
               with_cognates=sum("cognates" in w for w in words), with_doublets=sum("doublets" in w for w in words),
               ancestry_links=sum(len(w.get("ancestry", [])) for w in words), ancestry_languages=len(lang_names),
               immediate_source_top=dict(first.most_common(15)), affix_entries=len(affixes),
               morphemes=dict(Counter(k[1] for k, t in inv.items() if not (k[1] == "base" and t["n"] < 3))), pie_roots=len(roots),
               etymology_texts=len(texts), text_shards=shard,
               bytes={p.name: p.stat().st_size for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "stats.json"})
    (OUT / "stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
