"""Chinese character tables of the ILM-Etym dataset.

One normalised file per source (each keeps its own licence), a merged view that
joins them by character, and derived tables: components with their semantic and
phonetic uses, phonetic series, formation-type counts and the stages table.

Reads data/etym/raw (see fetch_sources.py), data/evobc and data/zh_glyph.
Writes datasets/ilm_etym/zh/ and data/etym/build/zh_characters.jsonl.gz (merged view).

Usage: python3 scripts/etym/build_zh.py
"""

import gzip
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/etym/raw"
OUT = ROOT / "datasets/ilm_etym/zh"
BUILD = ROOT / "data/etym/build"

# Stages in chronological order. Dates are conventional ranges for the period in
# which the form was in ordinary use (negative = BCE).
STAGES = [
    ("oracle", "甲骨文", "oracle-bone script", -1250, -1046, "incised on turtle shell and ox bone (late Shang divination records)"),
    ("bronze", "金文", "bronze inscriptions", -1250, -256, "cast or incised on ritual bronzes (Shang and Zhou)"),
    ("spring_autumn", "春秋文字", "Spring and Autumn scripts", -770, -476, "regional bronze, covenant and seal texts"),
    ("warring_states", "戰國文字", "Warring States scripts", -475, -221, "bamboo slips, silk, seals, coins, pottery; strong regional variation"),
    ("seal", "小篆", "small seal script", -221, 220, "Qin standard; the head forms of the Shuowen Jiezi (100 CE)"),
    ("clerical", "隸書", "clerical script", -206, 220, "brush on slips and stone; strokes replace curves (libian)"),
    ("regular", "楷書", "regular script", 220, 2100, "the standard brush and print form since the third century CE"),
    ("simplified", "简化字", "simplified characters", 1956, 2100, "mainland standard since the 1956 scheme and the 1964 and 2013 lists"),
]
EVOBC_TO_STAGE = {0: "oracle", 1: "bronze", 2: "seal", 3: "spring_autumn", 4: "warring_states", 5: "clerical"}
LIUSHU = {"p": ("pictogram", "象形"), "i": ("ideogram", "指事"), "ic": ("ideogrammic compound", "會意"),
          "psc": ("phono-semantic compound", "形聲"), "j": ("phonetic loan", "假借"), "h": ("derivative cognate", "轉注")}
MMAH = {"pictographic": "pictogram", "ideographic": "ideogrammic compound", "pictophonetic": "phono-semantic compound"}
UNIHAN_KEEP = ["kRSUnicode", "kTotalStrokes", "kDefinition", "kMandarin", "kCantonese", "kTang", "kFanqie", "kJapaneseOn", "kKorean",
               "kVietnamese", "kPhonetic", "kGSR", "kCangjie", "kSimplifiedVariant", "kTraditionalVariant", "kSemanticVariant",
               "kSpecializedSemanticVariant", "kZVariant", "kTGHZ2013", "kUnihanCore2020", "kHanyuPinlu", "kKangXi", "kSBGY"]
IDC = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻〾")


def is_han(c):
    o = ord(c)
    return 0x3400 <= o <= 0x9FFF or 0x20000 <= o <= 0x323AF or 0xF900 <= o <= 0xFAFF or 0x2E80 <= o <= 0x2FDF


def cps(value):
    """Characters named by a Unihan variant field ('U+5B78<kMatthews U+...')."""
    return [chr(int(m, 16)) for m in re.findall(r"U\+([0-9A-F]{4,6})", value)]


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def unihan():
    raw = defaultdict(dict)
    with zipfile.ZipFile(RAW / "Unihan.zip") as z:
        for name in z.namelist():
            for line in z.read(name).decode("utf-8").splitlines():
                if line.startswith("U+"):
                    cp, field, value = line.split("\t", 2)
                    if field in UNIHAN_KEEP:
                        raw[chr(int(cp[2:], 16))][field] = value
    out = {}
    for c, f in raw.items():
        rs = f.get("kRSUnicode", "").split()[0] if f.get("kRSUnicode") else None
        m = re.match(r"(\d+)('*)\.(-?\d+)", rs or "")
        rec = dict(char=c, cp=f"U+{ord(c):04X}")
        if m:
            rec["radical"] = dict(kangxi=int(m.group(1)), char=chr(0x2F00 + int(m.group(1)) - 1), simplified_form=bool(m.group(2)),
                                  residual_strokes=int(m.group(3)))
        if f.get("kTotalStrokes"):
            rec["strokes"] = int(f["kTotalStrokes"].split()[0])
        if f.get("kDefinition"):
            rec["definition_en"] = f["kDefinition"]
        readings = {}
        for key, name in (("kMandarin", "mandarin"), ("kCantonese", "cantonese"), ("kTang", "tang"), ("kFanqie", "fanqie"),
                          ("kJapaneseOn", "japanese_on"), ("kKorean", "korean"), ("kVietnamese", "vietnamese")):
            if f.get(key):
                readings[name] = f[key].split()
        if readings:
            rec["readings"] = readings
        variants = {name: cps(f[key]) for key, name in (("kSimplifiedVariant", "simplified"), ("kTraditionalVariant", "traditional"),
                    ("kSemanticVariant", "semantic"), ("kSpecializedSemanticVariant", "specialized_semantic"), ("kZVariant", "shape"))
                    if f.get(key)}
        variants = {k: [v for v in vs if v != c] for k, vs in variants.items()}
        variants = {k: v for k, v in variants.items() if v}
        if variants:
            rec["variants"] = variants
        index = {name: f[key] for key, name in (("kPhonetic", "phonetic_class"), ("kGSR", "grammata_serica_recensa"), ("kCangjie", "cangjie"),
                 ("kKangXi", "kangxi_position"), ("kSBGY", "guangyun_position"), ("kHanyuPinlu", "hanyu_pinlu")) if f.get(key)}
        if index:
            rec["index"] = index
        lists = [name for key, name in (("kTGHZ2013", "tonggui_2013"), ("kUnihanCore2020", "unihan_core_2020")) if f.get(key)]
        if lists:
            rec["lists"] = lists
        out[c] = rec
    return out


def ids_table():
    out = {}
    for line in (RAW / "ids.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("U+"):
            _, c, *seqs = line.split("\t")
            seqs = [re.sub(r"\[[A-Z]+\]$", "", s) for s in seqs]
            seqs = [s for s in dict.fromkeys(seqs) if s and s != c]
            if seqs:
                out[c] = seqs
    return out


def mmah():
    out = {}
    for line in (RAW / "makemeahanzi_dictionary.txt").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        e = d.get("etymology") or {}
        rec = dict(char=d["character"], definition_en=d.get("definition"), pinyin=d.get("pinyin"), decomposition=d.get("decomposition"),
                   radical=d.get("radical"), formation=MMAH.get(e.get("type")), semantic=e.get("semantic"), phonetic=e.get("phonetic"),
                   hint=e.get("hint"))
        out[d["character"]] = {k: v for k, v in rec.items() if v not in (None, [], "")}
    return out


def wiktionary():
    out = {}
    with open(RAW / "kaikki_zh_character.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            c = d.get("word", "")
            if len(c) != 1 or not is_han(c):
                continue
            rec = out.setdefault(c, dict(char=c, analyses=[], texts=[], readings={}))
            ana = {}
            for t in d.get("etymology_templates", []):
                a = t.get("args", {})
                if t["name"] == "liushu" and a.get("1") in LIUSHU and "formation" not in ana:
                    ana["formation"], ana["formation_zh"] = LIUSHU[a["1"]]
                elif t["name"] == "Han compound" and "components" not in ana:
                    comps = []
                    for i in range(1, 9):
                        if a.get(str(i)):
                            role = {"s": "semantic", "p": "phonetic", "a": "abbreviated"}.get(a.get(f"c{i}", ""), None)
                            item = dict(char=a[str(i)])
                            for k, v in (("role", role), ("gloss", a.get(f"t{i}")), ("old_chinese", a.get(f"tr{i}")), ("shown_as", a.get(f"alt{i}"))):
                                if v:
                                    item[k] = v
                            comps.append(item)
                    if comps:
                        ana["components"] = comps
                    if a.get("ls") in LIUSHU and "formation" not in ana:
                        ana["formation"], ana["formation_zh"] = LIUSHU[a["ls"]]
                    if a.get("tr"):
                        ana["old_chinese"] = a["tr"]
                elif t["name"] == "Han simp" and "simplified_from" not in ana and a.get("1"):
                    ana["simplified_from"] = dict(char=a["1"], replaced=a.get("f"), by=a.get("t"))
            if ana and ana not in rec["analyses"]:
                rec["analyses"].append(ana)
            text = (d.get("etymology_text") or "").strip()
            if text and text not in rec["texts"]:
                rec["texts"].append(text)
            for s in d.get("sounds", []):
                tags = s.get("tags", [])
                val = s.get("zh_pron") or s.get("ipa")
                if not val:
                    continue
                key = "middle_chinese" if "Middle-Chinese" in tags else ("old_chinese_baxter_sagart" if "Old-Chinese" in tags and "Baxter-Sagart" in tags
                      else ("old_chinese_zhengzhang" if "Old-Chinese" in tags and "Zhengzhang" in tags else None))
                if key and val not in rec["readings"].setdefault(key, []):
                    rec["readings"][key].append(val)
    out = {c: {k: v for k, v in r.items() if v} for c, r in out.items()}
    return {c: r for c, r in out.items() if len(r) > 1}


SHENG = re.compile(r"([^\s，。、从亦皆]{1,2}?)(省)?(亦)?聲")
CONG = re.compile(r"[从從]([^\s，。、从從聲省]{1,2}?)(?=[，。、从從省]|[^\s，。、]聲|$)")


def shuowen():
    """Xu Shen's entries with his own analysis parsed out of the explanation:
    '从X，Y聲' is a semantic part X and a phonetic part Y."""
    out, duan = [], []
    for path in sorted((RAW / "shuowen_repo/data").glob("*.json"), key=lambda p: int(p.stem)):
        d = json.loads(path.read_text(encoding="utf-8"))
        text = d.get("explanation") or ""
        phon = [m.group(1) for m in SHENG.finditer(text) if m.group(1) and is_han(m.group(1)[-1])]
        phon = [p[-1] for p in phon]
        sem = [m.group(1)[0] for m in CONG.finditer(text) if is_han(m.group(1)[0])]
        sem = [s for s in dict.fromkeys(sem) if s not in phon]
        kind = ("phono-semantic compound" if phon else "pictogram" if "象形" in text else "ideogram" if "指事" in text
                else "ideogrammic compound" if len(sem) >= 2 or "會意" in text else None)
        rec = dict(id=d["id"], char=d["wordhead"], volume=d.get("volume"), radical=d.get("radical"), text=text,
                   fanqie=d.get("pronunciation") or None, pinyin=d.get("pinyin_full") or None, components=d.get("components") or None,
                   formation=kind, semantic=sem or None, phonetic=list(dict.fromkeys(phon)) or None,
                   abbreviated_phonetic=bool(re.search(r"省聲", text)) or None,
                   variants=[dict(char=v.get("wordhead"), text=v.get("explanation")) for v in d.get("variants") or []] or None,
                   xu_xuan_note=d.get("xuan_note") or None, xu_kai_note=d.get("kai_note") or None)
        out.append({k: v for k, v in rec.items() if v is not None})
        notes = [dict(text=n.get("explanation"), note=n.get("note")) for n in d.get("duan_notes") or []]
        if notes:
            duan.append(dict(id=d["id"], char=d["wordhead"], notes=notes))
    return out, duan


def stage_index():
    """Which stages have glyph images for a character, and how many, per store."""
    idx = defaultdict(lambda: defaultdict(dict))
    ev = ROOT / "data/evobc"
    if (ev / "char.npy").exists():
        chars = json.loads((ev / "chars.json").read_text(encoding="utf-8"))
        chars = chars["chars"] if isinstance(chars, dict) else chars
        pair = Counter(zip(np.load(ev / "char.npy").tolist(), np.load(ev / "era.npy").tolist()))
        for (ci, era), n in pair.items():
            if len(chars[ci]) == 1:
                idx[chars[ci]][EVOBC_TO_STAGE[era]]["evobc"] = n
    main = json.loads((RAW / "obimd_main_character.json").read_text(encoding="utf-8"))
    count = Counter()
    for piece in json.loads((RAW / "obimd_data.json").read_text(encoding="utf-8")):
        for g in piece.get("RecordUtilSentenceGroupVoList") or []:
            for ch in g.get("RecordUtilOracleCharVoList") or []:
                cp = (main.get(ch.get("Label")) or {}).get("codepoint")
                if cp and len(cp) == 1:
                    count[cp] += 1
    for c, n in count.items():
        idx[c]["oracle"]["obimd"] = n
    return idx


def frequency():
    z = ROOT / "data/zh_glyph"
    if not (z / "omega.json").exists():
        return {}
    omega = json.loads((z / "omega.json").read_text(encoding="utf-8"))["omega"]
    counts = np.load(z / "counts.npy")
    order = np.argsort(-counts, kind="stable")
    rank = np.empty(len(counts), np.int64)
    rank[order] = np.arange(1, len(counts) + 1)
    return {c: dict(count=int(counts[i]), rank=int(rank[i])) for i, c in enumerate(omega) if len(c) == 1 and counts[i] > 0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    U, I, M, W = unihan(), ids_table(), mmah(), wiktionary()
    S, duan = shuowen()
    S_by = defaultdict(list)
    for s in S:
        S_by[s["char"]].append(s)
    stages, freq = stage_index(), frequency()
    keep = set(M) | set(W) | set(S_by) | set(stages) | set(freq) | {c for c in U if 0x4E00 <= ord(c) <= 0x9FFF}
    keep = sorted((c for c in keep if len(c) == 1 and is_han(c)), key=ord)
    dump(OUT / "unihan.jsonl.gz", (U[c] for c in keep if c in U))
    with gzip.open(OUT / "ids.tsv.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        for c in keep:
            if c in I:
                f.write(f"{c}\t" + "\t".join(I[c]) + "\n")
    dump(OUT / "makemeahanzi.jsonl.gz", (M[c] for c in keep if c in M))
    dump(OUT / "wiktionary_glyph_origin.jsonl.gz", (W[c] for c in keep if c in W))
    dump(OUT / "shuowen.jsonl.gz", S)
    dump(OUT / "shuowen_duan_notes.jsonl.gz", duan)
    with open(OUT / "stages.tsv", "w", encoding="utf-8") as f:
        f.write("rank\tstage\tname_zh\tname_en\tyear_from\tyear_to\tmedium\n")
        for i, row in enumerate(STAGES, 1):
            f.write(f"{i}\t" + "\t".join(str(x) for x in row) + "\n")
    with open(OUT / "frequency.tsv", "w", encoding="utf-8") as f:
        f.write("char\tcount\trank\n")
        for c, v in sorted(freq.items(), key=lambda kv: kv[1]["rank"]):
            f.write(f"{c}\t{v['count']}\t{v['rank']}\n")
    # ---- merged view and derived tables
    sem_use, phon_use, in_ids = defaultdict(list), defaultdict(list), Counter()
    types = Counter()
    agree = Counter()
    merged = []
    for c in keep:
        rec = dict(U.get(c, dict(char=c, cp=f"U+{ord(c):04X}")))
        if c in I:
            rec["ids"] = I[c]
            for x in set("".join(I[c])) - IDC - {c}:
                in_ids[x] += 1
        votes = {}
        if c in M:
            rec["makemeahanzi"] = {k: v for k, v in M[c].items() if k != "char"}
            if M[c].get("formation"):
                votes["makemeahanzi"] = (M[c]["formation"], M[c].get("semantic"), M[c].get("phonetic"))
        if c in W:
            rec["wiktionary"] = {k: v for k, v in W[c].items() if k != "char"}
            for a in W[c].get("analyses", []):
                if a.get("formation"):
                    comps = a.get("components", [])
                    votes["wiktionary"] = (a["formation"], next((x["char"] for x in comps if x.get("role") == "semantic"), None),
                                           next((x["char"] for x in comps if x.get("role") == "phonetic"), None))
                    break
        if c in S_by:
            rec["shuowen"] = [{k: v for k, v in s.items() if k != "char"} for s in S_by[c]]
            s0 = S_by[c][0]
            if s0.get("formation"):
                votes["shuowen"] = (s0["formation"], (s0.get("semantic") or [None])[0], (s0.get("phonetic") or [None])[0])
        if votes:
            kinds = Counter(v[0] for v in votes.values())
            top, n = kinds.most_common(1)[0]
            sems = [v[1] for v in votes.values() if v[1]]
            phons = [v[2] for v in votes.values() if v[2]]
            rec["formation"] = dict(type=top if n >= 2 or len(votes) == 1 else None, sources_agreeing=n, sources=len(votes),
                                    by_source={k: dict(type=v[0], semantic=v[1], phonetic=v[2]) for k, v in votes.items()},
                                    semantic=Counter(sems).most_common(1)[0][0] if sems else None,
                                    phonetic=Counter(phons).most_common(1)[0][0] if phons else None)
            types[rec["formation"]["type"] or "sources disagree"] += 1
            if len(votes) >= 2:
                agree["type_agree" if n == len(votes) else "type_differ"] += 1
                if len(set(phons)) == 1 and len(phons) >= 2:
                    agree["phonetic_agree"] += 1
                elif len(phons) >= 2:
                    agree["phonetic_differ"] += 1
            if rec["formation"]["semantic"]:
                sem_use[rec["formation"]["semantic"]].append(c)
            if rec["formation"]["phonetic"]:
                phon_use[rec["formation"]["phonetic"]].append(c)
        if c in stages:
            rec["stages"] = {s: dict(v) for s, v in stages[c].items()}
        if c in freq:
            rec["frequency"] = freq[c]
        merged.append(rec)
    dump(BUILD / "zh_characters.jsonl.gz", merged)
    with open(OUT / "components.tsv", "w", encoding="utf-8") as f:
        f.write("component\tas_semantic\tas_phonetic\tin_ids\tsemantic_examples\tphonetic_examples\n")
        comps = sorted(set(sem_use) | set(phon_use) | set(in_ids), key=lambda x: -(len(sem_use.get(x, [])) + len(phon_use.get(x, [])) + in_ids[x]))
        for x in comps:
            f.write(f"{x}\t{len(sem_use.get(x, []))}\t{len(phon_use.get(x, []))}\t{in_ids[x]}\t{''.join(sem_use.get(x, [])[:12])}\t{''.join(phon_use.get(x, [])[:12])}\n")

    def final(c):
        r = (U.get(c, {}).get("readings") or {}).get("mandarin")
        return r[0] if r else None

    def strip_tone(p):
        table = str.maketrans("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ", "aaaaeeeeiiiioooouuuuüüüü")
        return p.translate(table) if p else None

    def rime(p):
        p = strip_tone(p)
        m = re.match(r"(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?(.*)", p or "")
        return m.group(2) if m else None

    series, same_syll, same_rime, pairs = [], 0, 0, 0
    for ph, members in sorted(phon_use.items(), key=lambda kv: -len(kv[1])):
        base = final(ph)
        rows = [dict(char=m, mandarin=final(m)) for m in members]
        for r in rows:
            if base and r["mandarin"]:
                pairs += 1
                same_syll += strip_tone(base) == strip_tone(r["mandarin"])
                same_rime += rime(base) == rime(r["mandarin"])
        series.append(dict(phonetic=ph, mandarin=base, size=len(members), members=rows))
    dump(OUT / "phonetic_series.jsonl.gz", series)
    stats = dict(characters=len(keep), with_unihan=sum(c in U for c in keep), with_ids=sum(c in I for c in keep),
                 with_makemeahanzi=sum(c in M for c in keep), with_wiktionary=sum(c in W for c in keep),
                 with_wiktionary_formation=sum(any(a.get("formation") for a in W[c].get("analyses", [])) for c in keep if c in W),
                 with_wiktionary_text=sum(bool(W[c].get("texts")) for c in keep if c in W),
                 shuowen_entries=len(S), shuowen_characters=len(S_by), shuowen_with_parsed_analysis=sum(bool(s.get("formation")) for s in S),
                 shuowen_formation=dict(Counter(s.get("formation") or "not parsed" for s in S)),
                 with_formation=sum(types.values()), formation_types=dict(types), source_agreement=dict(agree),
                 semantic_components=len(sem_use), phonetic_components=len(phon_use),
                 phonetic_series_pairs=pairs, phonetic_same_syllable=same_syll / max(pairs, 1), phonetic_same_rime=same_rime / max(pairs, 1),
                 with_stage_images=len([c for c in keep if c in stages]),
                 stage_characters={s[0]: sum(1 for c in stages if s[0] in stages[c]) for s in STAGES if any(s[0] in stages[c] for c in stages)},
                 stage_images={s[0]: sum(sum(stages[c][s[0]].values()) for c in stages if s[0] in stages[c]) for s in STAGES
                               if any(s[0] in stages[c] for c in stages)},
                 characters_in_all_six_old_stages=sum(1 for c in stages if len(stages[c]) >= 6), with_frequency=len(freq))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
