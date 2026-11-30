"""Parse the three books the owner placed in the Drive folder into structured records.

  english-root-dictionary-jin.tex    roots, their words, morpheme analyses
  english-affix-dictionary-jin.tex   prefixes and suffixes, their words, morpheme analyses
  word-origins-pdf2tex.tex           word histories with dated first attestations

The books are under copyright. Their text goes only to data/etym/private/
(ignored by git) and to the owner's Drive; this script writes nothing but counts
into the repository (datasets/ilm_etym/private_tier_stats.json).

Usage: python3 scripts/etym/parse_books.py
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOKS = ROOT / "data/drive_books"
OUT = ROOT / "data/etym/private"
STATS = ROOT / "datasets/ilm_etym/private_tier_stats.json"

# ----------------------------------------------------------------------------
# shared normalisation of the Mathpix transcriptions
# ----------------------------------------------------------------------------

_CMD = re.compile(r"\\(?:mathrm|mathbf|boldsymbol|operatorname|text|overline|underline|mathit|textbf|textit|textup)\b")
_DROP = re.compile(r"\\(?:quad|qquad|cdots|cdot|circ|ldots|prime|sim|textbar|theta|min|,|;|!| )")
_LONGTABLE = re.compile(r"\\begin\{longtable\}.*?\\endhead\n", re.S)
_HYPER = re.compile(r"\\hypertarget\{[^}]*\}\{%?\s*")
_SPACED = re.compile(r"(?<![A-Za-z])((?:[A-Za-z] ){1,}[A-Za-z])(?![A-Za-z])")


def norm(s):
    """Plain text with full-width brackets for the analysis notation."""
    s = s.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ")
    s = s.replace("\\langle", "〈").replace("\\rangle", "〉").replace("\\&", "&")
    s = _CMD.sub(" ", s)
    s = _DROP.sub(" ", s)
    s = re.sub(r"\^\s*\{[^{}]*\}", " ", s)  # superscript marks (frequency grades)
    s = s.replace("{[}", "［").replace("{]}", "］").replace("{", " ").replace("}", " ")
    for a, b in (("(", "（"), (")", "）"), ("=", "＝"), ("+", "＋"), ("<", "〈"), ("＜", "〈"), ("《", "〈"), ("〔", "［"), ("〕", "］"),
                 ("[", "［"), ("]", "］"), ("，", ", "), ("；", "; "), ("：", ": "), ("＇", "'"), ("．", ". "), ("／", "/"), ("－", "-")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def join_spaced(s):
    """Math mode spells italic words letter by letter: 'f a c' is 'fac'."""
    return _SPACED.sub(lambda m: m.group(1).replace(" ", ""), s)


MORPH = re.compile(r"(?P<surf>[A-Za-z][A-Za-z\-]*)\s*(?:〈\s*(?P<under>[A-Za-z][A-Za-z\-]*)\s*)?（\s*＝\s*(?P<mean>[^（）]*?)\s*）")
HEAD = re.compile(r"^(?P<word>[A-Za-z][A-Za-z\-' ]*?)\s*(?P<stars>[＊\*]{0,3})\s*(?:［(?P<pron>[^］]*)］)?\s*$")
LANG = {"拉丁语": "Latin", "希腊语": "Greek", "法语": "French", "古法语": "Old French", "意大利语": "Italian", "西班牙语": "Spanish",
        "德语": "German", "阿拉伯语": "Arabic", "古英语": "Old English", "中古英语": "Middle English", "梵语": "Sanskrit",
        "盎格鲁": "Anglo-Saxon", "日耳曼语": "Germanic", "荷兰语": "Dutch", "凯尔特语": "Celtic", "希伯来语": "Hebrew", "波斯语": "Persian"}


def blocks(text):
    """The document as an ordered list of ('row', left, right) and ('para', text)."""
    text = _LONGTABLE.sub("\n\n@@TABLE@@\n", text)
    text = text.replace("\\bottomrule\n\\end{longtable}", "\n@@END@@\n\n")
    text = _HYPER.sub("", text)
    out, in_table = [], False
    for chunk in re.split(r"\n\s*\n", text):
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk.startswith("@@TABLE@@"):
            in_table, chunk = True, chunk[len("@@TABLE@@"):]
        ended = "@@END@@" in chunk
        chunk = chunk.replace("@@END@@", "")
        if in_table:
            for row in re.split(r"\\\\\s*\n?", chunk):
                if " & " in row or row.strip().startswith("&"):
                    left, _, right = row.partition("&")
                    out.append(("row", norm(left), norm(right)))
                elif row.strip():
                    out.append(("para", norm(row)))
        else:
            m = re.match(r"\\(sub)*section\{(.*?)\}\\label\{[^}]*\}\}?", chunk, re.S)
            if m:
                out.append(("head", norm(m.group(2)), "section" if not m.group(1) else "subsection"))
                rest = chunk[m.end():].strip()
                if rest:
                    out.append(("para", norm(rest)))
            else:
                out.append(("para", norm(chunk)))
        if ended:
            in_table = False
    return out


def morphemes(bracket):
    found = []
    for m in MORPH.finditer(join_spaced(bracket)):
        found.append(dict(surface=m.group("surf").strip("-").lower(), underlying=(m.group("under") or "").strip("-").lower() or None,
                          meaning=re.sub(r"\s+", " ", m.group("mean")).strip(" ,")))
    return found


def in_order(word, parts):
    """True when the surface morphemes occur in the word in order (a final vowel of a
    stem may be dropped before a suffix)."""
    w, pos = re.sub(r"[^a-z]", "", word.lower()), 0
    for p in parts:
        p = re.sub(r"[^a-z]", "", p)
        if not p:
            return False
        i = w.find(p, pos)
        if i < 0 and len(p) > 3:
            i = w.find(p[:-1], pos)
            p = p[:-1]
        if i < 0:
            return False
        pos = i + len(p)
    return True


def split_right(right):
    """Analysis bracket, literal gloss and the rest of an entry's right-hand cell."""
    m = re.match(r"\s*［([^］]*（＝[^］]*)］\s*(.*)$", right)
    if not m:
        return None, None, right
    inner, rest = m.group(1), m.group(2)
    ms = list(MORPH.finditer(join_spaced(inner)))
    gloss = inner
    for mm in MORPH.finditer(inner):
        gloss = gloss.replace(mm.group(0), " ")
    gloss = re.sub(r"[＋〈\s]+", " ", gloss).strip()
    gloss = gloss if re.search(r"[\u4e00-\u9fff]", gloss) else None
    return inner, gloss, rest


def parse_definition(rest):
    """Part of speech, the English definition, the Chinese definition and one example."""
    rest = rest.strip()
    pos = None
    m = re.match(r"((?:adj|adv|vt|vi|v|n|a|ad|prep|conj|int|pron)\s*\.(?:\s*/\s*(?:vt|vi|v|n|a)\s*\.)?)\s*", rest)
    if m:
        pos, rest = re.sub(r"\s+", "", m.group(1)), rest[m.end():]
    example = None
    m = re.search(r"(?:ex）|（e）)\s*(.+)$", rest)
    if m:
        example, rest = m.group(1).strip(), rest[: m.start()].strip()
    m = re.search(r"[\u4e00-\u9fff【〈]", rest)
    en, zh = (rest[: m.start()].strip(" ,;"), rest[m.start():].strip()) if m else (rest.strip(), None)
    return pos, en or None, zh, example


# ----------------------------------------------------------------------------
# the two Jin dictionaries
# ----------------------------------------------------------------------------

UNIT = re.compile(r"^(词根|前缀|后缀|前綴|后綴|部範)\s*(?P<forms>[A-Z][A-Z, ]*[A-Z]|[A-Z])\s*(?:［(?P<var1>[A-Z, ]+)］|（(?P<var2>[A-Z, ]+)）)?"
                  r"\s*(?:（\d+）|\d+)?\s*(?P<rest>.*)$")
ORIGIN = re.compile(r"来自\s*(?P<lang>[一-鿿\-—]{2,12}?)的(?:词根)?\s*(?P<forms>[a-z][a-z, ]*?)\s*意为\s*(?P<mean>[A-Za-z][A-Za-z, \-']*)")
ORIGIN2 = re.compile(r"来[源自]于?\s*(?P<lang>[一-鿿\-—]{2,12}?)\s*,?\s*意为\s*[＂\"“]?\s*(?P<mean>[A-Za-z][A-Za-z, \-']*)")
HEADS = re.compile(r"(?P<word>[A-Za-z][A-Za-z\-']*(?: [a-z][a-z\-']*)?)\s*(?P<mark>(?:\^\s*)?[＊\*★®\-]{0,4})\s*［(?P<pron>[^］]*)］")
POS_AT = re.compile(r"(?:(?<=\s)|^)(?:n|a|v|vt|vi|ad|adj|adv|prep|conj|a d j|a d v)\s*\.\s*(?=\S)")
HINT = re.compile(r"((?:[A-Za-z][A-Za-z\-]*\s*(?:〈\s*[A-Za-z][A-Za-z\-]*\s*)?（\s*＝[^（）]*）\s*,?\s*)+)")
ROOTDECL = re.compile(r"-\s*(?P<forms>[a-z]+(?:\s*/\s*[a-z]+)*)\s*（\s*＝\s*(?P<mean>[^（）]*)）")
FAMILY = re.compile(r"(?P<word>[A-Za-z][A-Za-z\-]+)\s*［(?P<pron>[^］]{1,40})］\s*(?P<zh>[^A-Za-z［］]{1,90})"
                    r"(?P<hint>(?:[A-Za-z][A-Za-z\-]*\s*(?:〈\s*[A-Za-z][A-Za-z\-]*\s*)?（\s*＝[^（）]*）\s*,?\s*)*)")
KIND = {"词根": "root", "前缀": "prefix", "前綴": "prefix", "部範": "prefix", "后缀": "suffix", "后綴": "suffix"}


def origins_of(text):
    lang = lambda g: next((v for k, v in LANG.items() if k in g), g)  # noqa: E731
    found = [dict(language=lang(o.group("lang")), forms=[f.strip() for f in o.group("forms").split(",") if f.strip()],
                  meaning=o.group("mean").strip(" ,")) for o in ORIGIN.finditer(text)]
    if not found:
        found = [dict(language=lang(o.group("lang")), forms=[], meaning=o.group("mean").strip(" ,")) for o in ORIGIN2.finditer(text)]
    return found


def segment(word, parts):
    """The word cut at its morphemes when every one is found in order, else None."""
    w, pos, cuts = re.sub(r"[^a-z]", "", word.lower()), 0, []
    for p in parts:
        p = re.sub(r"[^a-z]", "", p)
        if not p:
            return None
        i = w.find(p, pos)
        if i < 0 and len(p) > 3:
            p = p[:-1]
            i = w.find(p, pos)
        if i < 0:
            return None
        if i > pos:
            cuts.append(w[pos:i])
        cuts.append(w[i : i + len(p)])
        pos = i + len(p)
    if pos < len(w):
        cuts.append(w[pos:])
    return "|".join(cuts)


def complete(word, parts, unit):
    """Add the unit's own morpheme (the section's root or affix) to an analysis that
    lists only the other parts, and order the parts as they occur in the word."""
    w = re.sub(r"[^a-z]", "", word.lower())
    have = {p["surface"] for p in parts}
    if unit is not None and not (have & set(unit["forms"] + unit["variants"])):
        best = max((f for f in unit["forms"] + unit["variants"] if f in w), key=len, default=None)
        if best:
            parts = parts + [dict(surface=best, underlying=None if best in unit["forms"] else unit["forms"][0],
                                  meaning=unit["origins"][0]["meaning"] if unit["origins"] else "", from_unit=True)]
    where = [(w.find(re.sub(r"[^a-z]", "", p["surface"])), i) for i, p in enumerate(parts)]
    if all(a >= 0 for a, _ in where):
        parts = [parts[i] for _, i in sorted(where)]
    return parts


def word_record(word, mark, pron, parts, gloss, body, unit, lecture, book, aligned, style):
    pos, en, zh, example = parse_definition(body)
    parts = complete(word, parts, unit) if parts or unit else parts
    seg = segment(word, [p["surface"] for p in parts]) if parts else None
    return dict(kind="word", word=word, grade=sum(mark.count(c) for c in "＊*★"), pronunciation_raw=(pron or "").strip() or None,
                morphemes=parts, segmentation=seg, analysis_in_order=seg is not None, literal_gloss_zh=gloss, pos=pos,
                definition_en=en, definition_zh=zh, example=example, unit=unit["id"] if unit else None, lecture=lecture,
                book=book, aligned=aligned, style=style)


def stream(text, unit, lecture, book, words, local_roots):
    """Family words written inline: 'word[pron] gloss 'prefix(=meaning)', after an
    optional '-root(=meaning)' declaration that holds until the next one."""
    root = None
    events = sorted([(m.start(), "root", m) for m in ROOTDECL.finditer(text)] + [(m.start(), "fam", m) for m in FAMILY.finditer(text)],
                    key=lambda e: e[0])
    for _, kind, m in events:
        if kind == "root":
            forms = [f.strip() for f in m.group("forms").split("/")]
            root = dict(id=f"{book}:root:{forms[0]}", kind="root", forms=forms, variants=[],
                        origins=[dict(language=None, forms=forms, meaning=m.group("mean").strip(" ,"))])
            local_roots.append(dict(kind="root_note", lecture=lecture, book=book, surface=forms[0], underlying=None,
                                    meaning=m.group("mean").strip(" ,"), forms=forms))
            continue
        word = m.group("word").lower()
        if len(word) < 3:
            continue
        parts = morphemes(m.group("hint") or "")
        ctx = root if root is not None else unit
        rec = word_record(word, "", m.group("pron"), parts, None, m.group("zh"), ctx, lecture, book, True, "family")
        if rec["morphemes"]:
            rec["unit"] = (unit or {}).get("id") if root is None else root["id"]
            words.append(rec)


def parse_jin(path, book):
    seq = blocks(path.read_text(encoding="utf-8"))
    units, by_id, words, notes, lecture, unit = [], {}, [], [], None, None
    for b in seq:
        kind = b[0]
        text = b[1] if kind != "row" else (b[1] + " " + b[2]).strip()
        if kind == "head" and b[1].upper().startswith("LECTURE"):
            lecture = int(re.sub(r"\D", "", b[1]) or 0) or lecture
            unit = None  # a section's root or affix holds only until the next lecture announces its own
            continue
        m = UNIT.match(text) if (kind in ("head", "para") or (kind == "row" and b[1].startswith(tuple(KIND)) and b[1].strip() not in KIND)) else None
        if m and "和补充词汇" not in text:
            label = KIND[m.group(1)]
            forms = [f.strip().lower() for f in m.group("forms").split(",") if f.strip()]
            variants = [f.strip().lower() for f in (m.group("var1") or m.group("var2") or "").split(",") if f.strip()]
            rest = m.group("rest").strip()
            uid = f"{book}:{label}:{forms[0]}"
            if uid in by_id:
                unit = by_id[uid]
                unit["lectures"].append(lecture)
                unit["variants"] = sorted(set(unit["variants"]) | set(variants) | set(forms[1:]) - set(unit["forms"]))
                if not unit["origins"]:
                    unit["origins"] = origins_of(rest)
                    unit["note_zh"] = unit["note_zh"] or rest or None
            else:
                unit = dict(id=uid, kind=label, forms=forms, variants=variants, origins=origins_of(rest), note_zh=rest or None,
                            lectures=[lecture], words=[])
                units.append(unit)
                by_id[uid] = unit
            continue
        if kind == "para":
            if unit is not None and not unit["origins"] and not unit["words"] and origins_of(text):
                unit["origins"], unit["note_zh"] = origins_of(text), text
            elif "（＝" in text:
                stream(text, unit, lecture, book, words, notes)
            continue
        if kind != "row":
            continue
        left, right = b[1], b[2]
        if left.strip() in KIND:  # a row listing the roots used in this lecture with their families
            stream(right, None, lecture, book, words, notes)
            continue
        heads = [(h.group("word").strip().lower(), h.group("mark"), h.group("pron")) for h in HEADS.finditer(left)]
        if not heads:
            h = HEAD.match(left)
            if not h or re.fullmatch(r"[\dA-Z ]{0,6}", right or ""):
                continue  # index rows (word & page)
            heads = [(h.group("word").strip().lower(), h.group("stars") or "", h.group("pron"))]
        heads = [h for h in heads if 2 < len(h[0]) <= 30]
        if not heads:
            continue
        inner, gloss, rest = split_right(right)
        if inner is not None and len(heads) == 1:
            w, mark, pron = heads[0]
            words.append(word_record(w, mark, pron, morphemes(inner), gloss, rest, None, lecture, book, True, "bracket"))
            words[-1]["unit"] = unit["id"] if unit else None
        else:
            cuts = [m.start() for m in POS_AT.finditer(right)]
            segs = [right[a:b] for a, b in zip(cuts, cuts[1:] + [len(right)])] if cuts else [right]
            if cuts and cuts[0] > 0:
                segs[0] = right[: cuts[0]] + segs[0]
            aligned = len(segs) == len(heads)
            if not aligned:
                segs = [right] + [""] * (len(heads) - 1) if len(heads) > 1 else [right]
            for (w, mark, pron), body in zip(heads, segs):
                hint = HINT.search(body)
                parts = morphemes(hint.group(1)) if hint and aligned else []
                body = (body[: hint.start()] + " " + body[hint.end():]) if hint and aligned else body
                words.append(word_record(w, mark, pron, parts, None, body if aligned else "", unit, lecture, book, aligned, "row"))
        for rec in words[-len(heads):]:
            if unit is not None and rec["word"] not in unit["words"]:
                unit["words"].append(rec["word"])
    return units, words + notes


# ----------------------------------------------------------------------------
# Ayto, Word Origins
# ----------------------------------------------------------------------------

LANGS = ("Indo-European|Proto-Indo-European|Germanic|Proto-Germanic|West Germanic|North Germanic|Old English|Middle English|English|"
         "Old Norse|Norse|Old French|Old Northern French|Anglo-Norman|Middle French|French|Norman French|Provençal|Old Provençal|"
         "Latin|Vulgar Latin|late Latin|medieval Latin|Medieval Latin|modern Latin|Greek|Byzantine Greek|Italian|Spanish|Portuguese|"
         "Catalan|Dutch|Middle Dutch|Low German|Middle Low German|German|Old High German|Middle High German|Old Saxon|Old Frisian|"
         "Frisian|Gothic|Swedish|Danish|Norwegian|Icelandic|Old Irish|Irish|Gaelic|Scottish Gaelic|Welsh|Celtic|Breton|Cornish|"
         "Sanskrit|Hindi|Urdu|Persian|Avestan|Arabic|Hebrew|Aramaic|Turkish|Russian|Old Church Slavonic|Polish|Czech|Lithuanian|"
         "Latvian|Hungarian|Finnish|Chinese|Japanese|Malay|Tamil|Nahuatl|Quechua|Algonquian|Egyptian|Akkadian|Semitic|Romanic|"
         "Old Italian|Old Spanish|Scots|Scottish|American English|Australian English|Yiddish|Afrikaans|Basque|Etruscan|Armenian|"
         "Tupi|Carib|Taino|Arawak|Hawaiian|Maori|Tibetan|Mongolian|Bengali|Sinhalese|Swahili|Romany|Flemish|Old Slavic|Slavic|Baltic")
CITED = re.compile(r"(?P<lang>(?:prehistoric |late |medieval |modern |Vulgar |ancient |classical )?(?:%s))\s+(?:(?:verb|noun|adjective|word|term|form|"
                   r"variant|derivative|compound|phrase|base|root|stem|prefix|suffix|ancestor|source|descendant)\s+)?\*?\\textit\{(?P<form>[^}]*)\}-?"
                   r"(?:\s*‘(?P<gloss>[^’]*)’)?" % LANGS)
ENTRY = re.compile(r"% source_pages=(?P<pages>[\d,\- ]+); headword=(?P<head>[^\n]*)\n(?P<body>.*?)(?=\n% source_pages=|\\end\{multicols\}|\Z)", re.S)


def plain(tex):
    tex = re.sub(r"\\textit\{([^}]*)\}", r"\1", tex)
    tex = re.sub(r"\\textsc\{([^}]*)\}", r"\1", tex)
    tex = re.sub(r"\\textbf\{\\sffamily ([^}]*)\}\\enspace", "", tex)
    tex = re.sub(r"\\(?:par|noindent|smallskip|footnotesize|symbolfont|enspace|sffamily)\b|\\hspace\{[^}]*\}|[{}]", " ", tex)
    return re.sub(r"\s+", " ", tex.replace("◆", " ")).strip()


def parse_ayto(path):
    text = path.read_text(encoding="utf-8")
    out = []
    for m in ENTRY.finditer(text):
        head, body = m.group("head").strip(), m.group("body")
        rel = re.search(r"◆\}\\hspace\{[^}]*\}\{\\footnotesize\\textsc\{([^}]*)\}\}", body)
        related = [w.strip().lower() for w in rel.group(1).split(",")] if rel else []
        main = body[: rel.start()] if rel else body
        see = re.search(r"\\enspace\s+see\s+\\textsc\{([^}]*)\}", main)
        cent = re.search(r"\\enspace\s*\[(\d{1,2}|OE|ME)\]", main)
        cited = [dict(language=c.group("lang"), form=c.group("form").strip(), gloss=c.group("gloss")) for c in CITED.finditer(main)]
        mentioned = [dict(word=w.strip().lower(), first_attested=c) for w, c in re.findall(r"\\textit\{([^}]*)\}(?:\s*‘[^’]*’)?\s*\[(\d{1,2}|OE|ME)\]", main)]
        txt = plain(re.sub(r"^.*?\\enspace\s*(?:\[(?:\d{1,2}|OE|ME)\])?", "", main, count=1, flags=re.S))
        out.append(dict(id=f"ayto:{head}:{len(out)}", headword=head, first_attested=cent.group(1) if cent and (cent.group(1) in ("OE", "ME") or 8 <= int(cent.group(1)) <= 21) else None,
                        see=[s.strip().lower() for s in see.group(1).split(",")] if see else [],
                        etymology=None if see else txt, cited_forms=cited, also_dated=mentioned, related=related,
                        source_pages=m.group("pages").strip()))
    return out


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def finish(units, words):
    """Quality label: an analysis is 'validated' when its morphemes are found in the
    word in order, the row was aligned, and any prefix sits at the start of the word."""
    prefixes = {f for u in units if u["kind"] == "prefix" for f in u["forms"] + u["variants"]}
    for w in words:
        if w["kind"] != "word":
            continue
        ok = bool(w["morphemes"]) and w["analysis_in_order"] and w["aligned"]
        if ok:
            cuts, at = w["segmentation"].split("|"), 0
            surf = [re.sub(r"[^a-z]", "", p["surface"]) for p in w["morphemes"]]
            lead = True
            for c in cuts:
                is_prefix = c in surf and (c in prefixes or any(p.get("underlying") in prefixes for p in w["morphemes"] if re.sub(r"[^a-z]", "", p["surface"]) == c))
                named_prefix = any(p.get("underlying") in prefixes for p in w["morphemes"] if re.sub(r"[^a-z]", "", p["surface"]) == c)
                if named_prefix and not lead:
                    ok = False
                lead = lead and is_prefix
                at += len(c)
        w["quality"] = "validated" if ok else ("unvalidated" if w["morphemes"] else "no_analysis")
    return words


def morpheme_table(words):
    table = defaultdict(lambda: dict(meanings=Counter(), underlying=Counter(), words=set(), books=set()))
    for w in words:
        items = w["morphemes"] if w["kind"] == "word" else [w]
        for p in items:
            if not p["surface"]:
                continue
            t = table[p["surface"]]
            if p["meaning"]:
                t["meanings"][p["meaning"]] += 1
            if p.get("underlying"):
                t["underlying"][p["underlying"]] += 1
            if w["kind"] == "word" and w.get("quality") == "validated":
                t["words"].add(w["word"])
            t["books"].add(w.get("book") or "affix")
    rows = []
    for form, t in sorted(table.items()):
        rows.append(dict(form=form, meanings=[m for m, _ in t["meanings"].most_common()], meaning_counts=dict(t["meanings"]),
                         underlying=[u for u, _ in t["underlying"].most_common()], words=sorted(t["words"]), n_words=len(t["words"]),
                         books=sorted(t["books"])))
    return rows


def main():
    stats = {}
    all_words = []
    for fname, book in (("english-root-dictionary-jin.tex", "roots"), ("english-affix-dictionary-jin.tex", "affixes")):
        units, words = parse_jin(BOOKS / fname, book)
        words = finish(units, words)
        entries = [w for w in words if w["kind"] == "word"]
        write(f"en_{book}_jin_units.jsonl", units)
        write(f"en_{book}_jin_words.jsonl", entries)
        all_words += words
        analysed = [w for w in entries if w["morphemes"]]
        stats[book] = dict(units=len(units), unit_kinds=dict(Counter(u["kind"] for u in units)),
                           units_with_origin=sum(bool(u["origins"]) for u in units),
                           word_entries=len(entries), distinct_words=len({w["word"] for w in entries}),
                           with_morpheme_analysis=len(analysed), analysis_in_order=sum(w["analysis_in_order"] for w in analysed),
                           distinct_words_segmented=len({w["word"] for w in analysed if w["analysis_in_order"]}),
                           validated=sum(w["quality"] == "validated" for w in entries),
                           distinct_words_validated=len({w["word"] for w in entries if w["quality"] == "validated"}),
                           by_style=dict(Counter(w["style"] for w in entries)),
                           with_definition_zh=sum(bool(w["definition_zh"]) for w in entries),
                           with_example=sum(bool(w["example"]) for w in entries))
    morph = morpheme_table(all_words)
    write("en_morphemes_jin.jsonl", morph)
    stats["morphemes"] = dict(distinct_forms=len(morph), with_meaning=sum(bool(m["meanings"]) for m in morph),
                              with_validated_word=sum(m["n_words"] > 0 for m in morph))
    ayto = parse_ayto(BOOKS / "word-origins-pdf2tex.tex")
    write("en_word_origins_ayto.jsonl", ayto)
    stats["word_origins"] = dict(entries=len(ayto), cross_references=sum(bool(a["see"]) for a in ayto),
                                 with_century=sum(a["first_attested"] is not None for a in ayto),
                                 cited_forms=sum(len(a["cited_forms"]) for a in ayto),
                                 cited_languages=len({c["language"] for a in ayto for c in a["cited_forms"]}),
                                 related_links=sum(len(a["related"]) for a in ayto),
                                 century_histogram=dict(sorted(Counter(a["first_attested"] for a in ayto if a["first_attested"]).items())))
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
