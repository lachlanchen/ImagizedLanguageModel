"""Qualify corpus-aligned pictured words against exact TLA lemma ID and German sense fields."""

from collections import Counter, defaultdict
import csv
import json
import re
from zipfile import ZipFile

from scripts.etym import tla_translation_data as d
from scripts.etym.prepare_tla_translation import ledger, original, write

OUT = d.ROOT / "references/evidence/tla_lexical_supervision"
MATERIAL = d.ROOT / "artifacts/tla_lexical_supervision"
PROTOCOL = d.ROOT / "references/tla_lexical_supervision_protocol.md"
PREP = "2883f3371338c789ce30497181e3f1f7035085493c9ab197177e2de2acf9d109"
UPSTREAM = "https://edoc.bbaw.de/files/"
FILES = {
    "TLA-lemmata-Wikidata-2024-README.md": (
        "5402",
        "2082e90130e647c3d23d62509459ee6a046bf38dcb7795ddc5120e7018edd26e",
    ),
    "TLA-lemmata-Wikidata-2024.csv": (
        "5402",
        "841bee82e1e3899caf529299216c0c5741f8b604654bc37d3c841beeaa14f23f",
    ),
    "vocabulary.zip": (
        "2919",
        "886bfd30d81e73bdd0158caa4eb94f9c047eca02ffac4c1a930e170e7265ce5a",
    ),
}
FIELDS = ("transliteration", "lemmatization", "UPOS", "glossing")
MEMBER = "aaew_wlist.json"
EDITIONS = ("csv2025", "snapshot2018")
# Deliberately conservative heuristic for broad, uncertain or purely editorial readings.
UNCERTAIN = re.compile(
    r"\?|\b(?:unbekannt\w*|unklar\w*|ungewiss\w*|unsicher\w*|unübersetzt\w*|unbestimmt\w*)\b",
    re.I,
)
GENERIC = re.compile(
    r"^(?:ein(?:e|en|er|es)?\s+(?:Art\s+(?:von\s+)?)?|Art\s+(?:von\s+)?)?"
    r"(?:Gott(?:heit)?|Göttin|Pflanze|Tier|Vogel|Fisch|Stein|Metall|Stoff|Gerät|Gefäß|Krankheit|Körperteil|"
    r"Personenname|Königsname|Ortsname|Name|Substanz|Bezeichnung|Titel|Epitheton|Wort|Verbum|Substantiv)"
    r"(?:\s*\(.*\))?$",
    re.I,
)


def sense_status(value):
    v = value.strip().strip("[]() .")
    if not any(c.isalpha() for c in v) or v.lower() in {
        "nn",
        "n.n",
        "n/a",
        "null",
        "unknown",
        "unleserlich",
    }:
        return "placeholder"
    if UNCERTAIN.search(v):
        return "uncertain"
    if GENERIC.fullmatch(v) or re.fullmatch(r"ein[e]?\s+\S+[- ](?:art|name)", v, re.I):
        return "generic"
    if re.match(r"^(?:s\.|siehe|vgl\.)\s", v, re.I):
        return "cross_reference"
    return "lexical"


def remaining_wording(value):
    """Remove nested editorial brackets, keeping the original field in the ledger."""
    outer = []
    stack = []
    for c in value:
        if c in "[(":
            stack.append(c)
        elif c in "])":
            if not stack or stack.pop() != {"]": "[", ")": "("}[c]:
                return ""
        elif not stack:
            outer.append(c)
    return "" if stack else "".join(outer)


def dictionary(wanted):
    index = defaultdict(lambda: defaultdict(list))
    inventory = Counter()
    for name, (_, h) in FILES.items():
        assert d.file_hash(MATERIAL / name) == h
    with (MATERIAL / "TLA-lemmata-Wikidata-2024.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        for n, r in enumerate(csv.DictReader(f)):
            inventory["csv_rows"] += 1
            inventory["csv_language_" + r["sensesLanguage"]] += 1
            if r["tlaID"] in wanted:
                index[r["tlaID"]]["csv2025"].append(
                    dict(
                        row=n,
                        id=r["tlaID"],
                        wikidata=r["wikidataID"],
                        name=r["transliterationLUT"],
                        language=r["sensesLanguage"],
                        senses=[r["senses"]]
                        if r["sensesLanguage"].lower() == "de" and r["senses"].strip()
                        else [],
                    )
                )
    with ZipFile(MATERIAL / "vocabulary.zip") as z:
        payload = z.read(MEMBER)
    assert (
        d.H(payload)
        == "62c4103b0887c0b039a3bb691a9b052348fcc473f8aff08d25d4eccf0ba2da16"
    )
    raw = json.loads(payload)
    for n, r in enumerate(raw):
        inventory["snapshot_rows"] += 1
        if r.get("_id") in wanted:
            senses = [
                t["value"]
                for t in (r.get("translations") or {}).get("translations", [])
                if t.get("lang") == "de" and (t.get("value") or "").strip()
            ]
            index[r["_id"]]["snapshot2018"].append(
                dict(
                    row=n,
                    id=r["_id"],
                    name=r.get("name"),
                    revision=r.get("_rev"),
                    state=r.get("revisionState"),
                    word_class=r.get("type"),
                    senses=senses,
                )
            )
    result = {}
    for lemma in sorted(wanted):
        rec = {e: index[lemma].get(e, []) for e in EDITIONS}
        broad = []
        passed = []
        for e, entries in rec.items():
            for entry in entries:
                entry["sense_status"] = [sense_status(s) for s in entry["senses"]]
                entry["lexical_wording"] = [
                    sense_status(s) == "lexical"
                    and sense_status(remaining_wording(s)) == "lexical"
                    for s in entry["senses"]
                ]
            if (
                len(entries) == 1
                and "lexical" in entries[0]["sense_status"]
                and (e != "snapshot2018" or entries[0]["state"] == "published")
            ):
                broad.append(e)
                if any(entries[0]["lexical_wording"]):
                    passed.append(e)
        result[lemma] = dict(
            entries=rec, broad=broad, qualified=passed, chosen=next(iter(passed), None)
        )
    return result, inventory


def raw_training_rows():
    info = json.loads(d.RECEIPT.read_bytes())
    train = list(d.train())
    accepted = {r.id: r for r in train}
    originals = d.ROOT / "datasets/ilm_etym/sources.json"
    pins = json.loads(originals.read_bytes())
    found = []
    for series in ("earlier_egyptian", "late_egyptian"):
        name = "tla_" + series + ".jsonl"
        path = original(name)
        assert d.file_hash(path) == pins[name]["sha256"] == info["originals"][series]
        with path.open("rb") as f:
            for i, line in enumerate(f):
                rid = f"tla:{series}:{i}"
                if rid not in accepted:
                    continue
                native = accepted[rid]
                item = json.loads(line)
                assert d.encode(item["hieroglyphs"], "source") == native.source
                spans = []
                offset = 0
                for j, w in enumerate(native.source):
                    if w:
                        spans.append(
                            dict(word=j, start=offset, end=offset + len(w), keys=w)
                        )
                    offset += len(w) + 1
                fields = {k: item[k] for k in FIELDS}
                seqs = [fields[k].split() for k in FIELDS]
                valid = [v.count("|") == 1 and all(v.split("|")) for v in seqs[1]]
                lemma_only = len(spans) == len(seqs[1]) and all(valid)
                lengths = [len(spans), *(len(v) for v in seqs)]
                strong = len(set(lengths)) == 1 and lengths[0] > 0 and lemma_only
                found.append(
                    dict(
                        id=rid,
                        corpus=series,
                        row=i,
                        component=native.component,
                        source_text=item["hieroglyphs"],
                        words=spans,
                        fields=fields,
                        counts=lengths,
                        lemma_aligned=lemma_only,
                        aligned=strong,
                        invalid_lemma_slots=[
                            j for j, yes in enumerate(valid) if not yes
                        ],
                    )
                )
    assert [r["id"] for r in found] == [r.id for r in train]
    return found


def occurrences():
    """Yield every strong training occurrence with its original and native address."""
    receipt = json.loads((OUT / "receipt.json").read_bytes())
    file = OUT / "occurrences.jsonl.gz"
    assert d.file_hash(file) == receipt["files"][file.name]
    yield from d.records(file)


def audit():
    assert (
        d.file_hash(d.RECEIPT) == PREP
        and d.file_hash(PROTOCOL)
        == "7ed2ded5788c47a5415418e07e246506d53eed3b9cfabc9275e4405ba7be751a"
    )
    rows = raw_training_rows()
    occ = []
    forms = defaultdict(Counter)
    ids = set()
    metrics = defaultdict(Counter)
    within = Counter()
    for r in rows:
        c = metrics[r["corpus"]]
        c["rows"] += 1
        c["positions"] += len(r["words"])
        c["lemma_aligned_rows"] += int(r["lemma_aligned"])
        c["lemma_aligned_positions"] += len(r["words"]) * r["lemma_aligned"]
        c["strong_rows"] += int(r["aligned"])
        if not r["aligned"]:
            continue
        rowforms = defaultdict(Counter)
        fieldcols = [r["fields"][k].split() for k in FIELDS]
        for pos, (w, reading, entry, pos_tag, gloss) in enumerate(
            zip(r["words"], *fieldcols, strict=True)
        ):
            lemma, canonical = entry.split("|")
            form = d.H(d.dump(w["keys"]))
            ids.add(lemma)
            forms[form][lemma] += 1
            rowforms[form][lemma] += 1
            occ.append(
                dict(
                    id=r["id"],
                    component=r["component"],
                    corpus=r["corpus"],
                    row=r["row"],
                    position=pos,
                    word=w["word"],
                    start=w["start"],
                    end=w["end"],
                    form=form,
                    lemma_id=lemma,
                    lemma_form=canonical,
                    transliteration=reading,
                    upos=pos_tag,
                    grammatical_gloss=gloss,
                )
            )
        repeated = [v for v in rowforms.values() if v.total() > 1]
        within["strong_rows_with_repeated_form"] += bool(repeated)
        within["strong_rows_with_same_form_different_ids"] += any(
            len(v) > 1 for v in repeated
        )
        within["positions_in_repeated_forms"] += sum(v.total() for v in repeated)
        within["positions_in_different_id_repeats"] += sum(
            v.total() for v in repeated if len(v) > 1
        )
    lex, inventory = dictionary(ids)
    byrow = defaultdict(list)
    for o in occ:
        byrow[o["id"]].append(o)
    types = defaultdict(set)
    ambiguous = defaultdict(Counter)
    poscounts = defaultdict(Counter)
    for r in rows:
        if not r["aligned"]:
            continue
        c = metrics[r["corpus"]]
        row_occ = byrow[r["id"]]
        c["strong_positions"] += len(row_occ)
        for o in row_occ:
            lemma = o["lemma_id"]
            match = lex[lemma]
            group = "multi_id_form" if len(forms[o["form"]]) > 1 else "single_id_form"
            ambiguous[group]["positions"] += 1
            ambiguous[group]["qualified"] += bool(match["chosen"])
            poscounts[o["upos"]]["positions"] += 1
            poscounts[o["upos"]]["qualified"] += bool(match["chosen"])
            o["dictionary"] = match["chosen"]
            o["field_dictionary"] = next(iter(match["broad"]), None)
            o["form_id_count"] = len(forms[o["form"]])
            for e in (*EDITIONS, "either"):
                ok = bool(match["chosen"]) if e == "either" else e in match["qualified"]
                c[e + "_positions"] += ok
                if ok:
                    types[e].add(lemma)
        for e in (*EDITIONS, "either"):
            c[e + "_complete_rows"] += all(
                bool(lex[o["lemma_id"]]["chosen"])
                if e == "either"
                else e in lex[o["lemma_id"]]["qualified"]
                for o in row_occ
            )

    OUT.mkdir(parents=True, exist_ok=True)
    outrows = [{k: v for k, v in r.items() if k != "words"} for r in rows]
    ledger(OUT / "rows.jsonl.gz", outrows)
    ledger(OUT / "occurrences.jsonl.gz", occ)
    forms_to_keys = {}
    for r in rows:
        for w in r["words"]:
            key = d.H(d.dump(w["keys"]))
            forms_to_keys[key] = w["keys"]
    ledger(
        OUT / "forms.jsonl.gz",
        (
            dict(form=h, keys=keys, aligned_counts=forms.get(h, {}))
            for h, keys in sorted(forms_to_keys.items())
        ),
    )
    ledger(OUT / "lexicon.jsonl.gz", (dict(lemma_id=k, **v) for k, v in lex.items()))
    pos = next(
        (
            r
            for r in rows
            if r["aligned"] and all(o["dictionary"] for o in byrow[r["id"]])
        ),
        None,
    )
    fail = next((r for r in rows if not r["aligned"]), None)
    if fail is None:
        fail = next(
            (r for r in rows if any(not o["dictionary"] for o in byrow[r["id"]])), None
        )
    if fail is None:
        fail = next(
            (r for r in rows if any(o["form_id_count"] > 1 for o in byrow[r["id"]])),
            None,
        )
    missing_entry = next(
        (
            r
            for r in rows
            if any(
                not any(lex[o["lemma_id"]]["entries"].values()) for o in byrow[r["id"]]
            )
        ),
        None,
    )
    specimens = (("positive", pos), ("failure", fail), ("absent_id", missing_entry))
    bank = d.train_palette()
    for tag, r in specimens:
        if r is None:
            continue
        image = d.pack(d.encode(r["source_text"], "source"), bank)
        (OUT / (tag + ".png")).write_bytes(image)
        anchors = byrow[r["id"]]
        write(
            OUT / (tag + ".json"),
            dict(
                row=r,
                occurrences=anchors,
                png_sha256=d.H(image),
                lexicon={
                    lemma: lex[lemma]
                    for lemma in sorted({o["lemma_id"] for o in anchors})
                },
            ),
        )
    paired = [r for r in lex.values() if len(r["qualified"]) == 2]
    totals = sum(metrics.values(), Counter())
    files = {
        p.name: d.file_hash(p)
        for p in sorted(OUT.iterdir())
        if p.name != "receipt.json"
    }
    info = dict(
        preparation_sha256=PREP,
        protocol_sha256=d.file_hash(PROTOCOL),
        code_sha256=d.file_hash(__file__),
        upstream={
            name: dict(url=UPSTREAM + group + "/" + name, sha256=h)
            for name, (group, h) in FILES.items()
        },
        snapshot_member=MEMBER,
        snapshot_member_sha256="62c4103b0887c0b039a3bb691a9b052348fcc473f8aff08d25d4eccf0ba2da16",
        gloss_screen_sha256=d.file_hash(
            d.ROOT / "references/tla_lexical_gloss_screen.md"
        ),
        inventory=inventory,
        content_pos=sum(
            (poscounts[k] for k in ("NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")),
            Counter(),
        ),
        by_corpus=metrics,
        totals=totals,
        within_row=within,
        distinct_aligned_ids=len(ids),
        distinct_qualified_ids={k: len(types[k]) for k in (*EDITIONS, "either")},
        ids_qualified_in_both=len(paired),
        both_exact_strings_disagree=sum(
            x["entries"][EDITIONS[0]][0]["senses"]
            != x["entries"][EDITIONS[1]][0]["senses"]
            for x in paired
        ),
        distinct_aligned_forms=len(forms),
        multiple_id_forms=sum(len(v) > 1 for v in forms.values()),
        train_word_only_max_correct=sum(max(v.values()) for v in forms.values()),
        by_native_ambiguity=ambiguous,
        by_upos=poscounts,
        editions_with_duplicate_records={
            e: sum(len(x["entries"][e]) > 1 for x in lex.values()) for e in EDITIONS
        },
        entries_by_sense_status={
            e: Counter(
                status
                for v in lex.values()
                for x in v["entries"][e]
                for status in x["sense_status"]
            )
            for e in EDITIONS
        },
        examples={k: r["id"] if r else None for k, r in specimens},
        files=files,
    )
    write(OUT / "receipt.json", info)
    print(d.file_hash(OUT / "receipt.json"), dict(totals))


if __name__ == "__main__":
    audit()
