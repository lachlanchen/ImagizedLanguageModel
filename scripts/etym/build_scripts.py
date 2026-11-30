"""Egyptian and Sumerian tables of the ILM-Etym dataset: two more logographic
scripts with dated text, so that a change of script or language over time can
be read off the data.

  egy/sentences.jsonl.gz       TLA sentences in Unicode hieroglyphs with transliteration, lemmas, dates (CC BY-SA 4.0)
  egy/demotic.jsonl.gz         TLA Demotic sentences (transliteration only; Demotic is not in Unicode)
  egy/signs.tsv                hieroglyph inventory: Gardiner code and class, counts by language stage
  egy/stages.tsv               stages of Egyptian with dates
  sux/signs_by_period.tsv      cuneiform sign inventory with counts per period (from SumTablets, CC BY 4.0)
  sux/periods.tsv              periods with dates, tablets, sign counts and unigram entropy

Usage: python3 scripts/etym/build_scripts.py
"""

import gzip
import json
import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/etym/raw"
SUM = ROOT / "data/raw/cuneiform"
OUT = ROOT / "datasets/ilm_etym"

EGY_STAGES = [("old_egyptian", "Old Egyptian", -2700, -2000), ("middle_egyptian", "Middle Egyptian", -2000, -1350),
              ("late_egyptian", "Late Egyptian", -1350, -700), ("demotic", "Demotic", -650, 450), ("coptic", "Coptic", 200, 1300)]
GARDINER = {"A": "man and his occupations", "B": "woman and her occupations", "C": "anthropomorphic deities", "D": "parts of the human body",
            "E": "mammals", "F": "parts of mammals", "G": "birds", "H": "parts of birds", "I": "amphibious animals, reptiles", "K": "fish and parts of fish",
            "L": "invertebrates and lesser animals", "M": "trees and plants", "N": "sky, earth, water", "NL": "nomes of Lower Egypt",
            "NU": "nomes of Upper Egypt", "O": "buildings and parts of buildings", "P": "ships and parts of ships", "Q": "domestic and funerary furniture",
            "R": "temple furniture and sacred emblems", "S": "crowns, dress, staves", "T": "warfare, hunting, butchery", "U": "agriculture, crafts, professions",
            "V": "rope, fibre, baskets, bags", "W": "vessels of stone and earthenware", "X": "loaves and cakes", "Y": "writings, games, music",
            "Z": "strokes and geometric figures", "AA": "unclassified"}
PERIOD_DATES = {"Uruk IV": (-3350, -3200), "Uruk III": (-3200, -3000), "ED I-II": (-2900, -2700), "ED IIIa": (-2600, -2500), "ED IIIb": (-2500, -2340),
                "Old Akkadian": (-2340, -2200), "Lagash II": (-2200, -2100), "Ur III": (-2100, -2000), "Early Old Babylonian": (-2000, -1900),
                "Old Babylonian": (-1900, -1600), "Middle Babylonian": (-1400, -1100), "Middle Assyrian": (-1400, -1000),
                "Neo-Assyrian": (-911, -612), "Neo-Babylonian": (-626, -539), "Achaemenid": (-547, -331), "Hellenistic": (-323, -63)}


def entropy(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values()) if n else 0.0


def stage_of(lo, hi, default):
    if lo is None or hi is None:
        return default
    mid = (lo + hi) / 2
    return next((s for s, _, a, b in EGY_STAGES[:3] if a <= mid < b), default)


def is_hiero(ch):
    return 0x13000 <= ord(ch) <= 0x143FF


def gardiner(ch):
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None, None
    code = name.replace("EGYPTIAN HIEROGLYPH ", "").replace("-", "")
    letters = "".join(c for c in code if c.isalpha())
    cls = letters if letters in GARDINER else (letters[:2] if letters[:2] in GARDINER else letters[:1])
    return code, cls if cls in GARDINER else None


def egyptian():
    out = OUT / "egy"
    out.mkdir(parents=True, exist_ok=True)
    rows, signs, per_stage = [], Counter(), defaultdict(Counter)
    for fname, corpus, default in (("tla_earlier_egyptian.jsonl", "earlier_egyptian", "middle_egyptian"), ("tla_late_egyptian.jsonl", "late_egyptian", "late_egyptian")):
        for k, line in enumerate((RAW / fname).read_text(encoding="utf-8").splitlines()):
            d = json.loads(line)
            lo = int(d["dateNotBefore"]) if str(d.get("dateNotBefore", "")).lstrip("-").isdigit() else None
            hi = int(d["dateNotAfter"]) if str(d.get("dateNotAfter", "")).lstrip("-").isdigit() else None
            stage = stage_of(lo, hi, default)
            h = d.get("hieroglyphs") or ""
            for ch in h:
                if is_hiero(ch):
                    signs[ch] += 1
                    per_stage[stage][ch] += 1
            rows.append(dict(id=f"tla:{corpus}:{k}", corpus=corpus, stage=stage, date_from=lo, date_to=hi, hieroglyphs=h,
                             transliteration=d.get("transliteration"), lemmas=(d.get("lemmatization") or "").split(),
                             upos=(d.get("UPOS") or "").split(), glossing=(d.get("glossing") or "").split(), translation_de=d.get("translation")))
    with gzip.open(out / "sentences.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    dem = []
    for k, line in enumerate((RAW / "tla_demotic.jsonl").read_text(encoding="utf-8").splitlines()):
        d = json.loads(line)
        dem.append(dict(id=f"tla:demotic:{k}", stage="demotic", date_from=d.get("dateNotBefore"), date_to=d.get("dateNotAfter"),
                        transliteration=d.get("transliteration"), lemmas=(d.get("lemmatization") or "").split(), upos=(d.get("UPOS") or "").split(),
                        glossing=(d.get("glossing") or "").split(), translation_de=d.get("translation")))
    with gzip.open(out / "demotic.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        for r in dem:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    stages = [s for s, *_ in EGY_STAGES[:3]]
    with open(out / "signs.tsv", "w", encoding="utf-8") as f:
        f.write("sign\tcode_point\tgardiner\tclass\tclass_meaning\tcount\t" + "\t".join(stages) + "\n")
        for ch, n in signs.most_common():
            code, cls = gardiner(ch)
            f.write(f"{ch}\tU+{ord(ch):05X}\t{code or ''}\t{cls or ''}\t{GARDINER.get(cls, '')}\t{n}\t" + "\t".join(str(per_stage[s][ch]) for s in stages) + "\n")
    with open(out / "stages.tsv", "w", encoding="utf-8") as f:
        f.write("rank\tstage\tname\tyear_from\tyear_to\n")
        for i, (s, name, a, b) in enumerate(EGY_STAGES, 1):
            f.write(f"{i}\t{s}\t{name}\t{a}\t{b}\n")
    cls_counts = Counter()
    for ch, n in signs.items():
        cls_counts[gardiner(ch)[1] or "?"] += n
    return dict(licence="CC BY-SA 4.0", source="Thesaurus Linguae Aegyptiae (premium sentence corpora v18/v19, Hugging Face)",
                sentences=len(rows), demotic_sentences=len(dem), sentences_by_stage=dict(Counter(r["stage"] for r in rows)),
                sign_tokens=sum(signs.values()), sign_types=len(signs), unigram_entropy_bits=round(entropy(signs), 3),
                unigram_entropy_by_stage={s: round(entropy(per_stage[s]), 3) for s in stages if per_stage[s]},
                sign_tokens_by_stage={s: sum(per_stage[s].values()) for s in stages if per_stage[s]},
                gardiner_class_share={k: round(v / sum(cls_counts.values()), 4) for k, v in cls_counts.most_common(8)},
                date_range=[min(r["date_from"] for r in rows if r["date_from"] is not None), max(r["date_to"] for r in rows if r["date_to"] is not None)])


def sumerian():
    out = OUT / "sux"
    out.mkdir(parents=True, exist_ok=True)
    per, tablets, genres = defaultdict(Counter), Counter(), defaultdict(Counter)
    for split in ("train", "validation", "test"):
        for batch in pq.ParquetFile(SUM / f"sumtablets_{split}.parquet").iter_batches(batch_size=1024, columns=["period", "genre", "glyphs"]):
            for row in batch.to_pylist():
                p = row["period"] or "unknown"
                tablets[p] += 1
                genres[p][row["genre"] or "unknown"] += 1
                for ch in row["glyphs"] or "":
                    if 0x12000 <= ord(ch) <= 0x1254F:
                        per[p][ch] += 1
    total = Counter()
    for c in per.values():
        total.update(c)
    periods = sorted(per, key=lambda p: PERIOD_DATES.get(p, (9999, 9999))[0])
    with open(out / "signs_by_period.tsv", "w", encoding="utf-8") as f:
        f.write("sign\tcode_point\tname\tcount\t" + "\t".join(periods) + "\n")
        for ch, n in total.most_common():
            try:
                name = unicodedata.name(ch).replace("CUNEIFORM SIGN ", "").replace("CUNEIFORM NUMERIC SIGN ", "numeric ")
            except ValueError:
                name = ""
            f.write(f"{ch}\tU+{ord(ch):05X}\t{name}\t{n}\t" + "\t".join(str(per[p][ch]) for p in periods) + "\n")
    with open(out / "periods.tsv", "w", encoding="utf-8") as f:
        f.write("period\tyear_from\tyear_to\ttablets\tsign_tokens\tsign_types\tunigram_entropy_bits\tmain_genre\n")
        for p in periods:
            a, b = PERIOD_DATES.get(p, ("", ""))
            f.write(f"{p}\t{a}\t{b}\t{tablets[p]}\t{sum(per[p].values())}\t{len(per[p])}\t{entropy(per[p]):.3f}\t{genres[p].most_common(1)[0][0]}\n")
    return dict(licence="CC BY 4.0", source="SumTablets (Simmons, Diehl Martinez and Jurafsky 2024), Hugging Face colesimmons/SumTablets",
                tablets=sum(tablets.values()), sign_tokens=sum(total.values()), sign_types=len(total), unigram_entropy_bits=round(entropy(total), 3),
                periods={p: dict(tablets=tablets[p], sign_tokens=sum(per[p].values()), sign_types=len(per[p]), entropy_bits=round(entropy(per[p]), 3))
                         for p in periods})


def main():
    stats = dict(egyptian=egyptian(), sumerian=sumerian())
    (OUT / "scripts_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
