"""Read back the actual training positions, editor fields and addressed external German entries."""

from collections import Counter
from csv import DictReader
import json
from zipfile import ZipFile

from scripts.etym import tla_translation_data as d
from scripts.etym.tla_lexical_supervision import OUT, MATERIAL, MEMBER, EDITIONS


def recount():
    seal = OUT / "receipt.json"
    expected = "dff2e113eb2772b02f8436d5c508b29917d4e27331759beee7c1f1d2ebbfc3c7"
    assert d.file_hash(seal) == expected
    rec = json.loads(seal.read_bytes())
    for name, sha in rec["files"].items():
        assert d.file_hash(OUT / name) == sha
    forms = {r["form"]: tuple(r["keys"]) for r in d.records(OUT / "forms.jsonl.gz")}
    lex = {r["lemma_id"]: r for r in d.records(OUT / "lexicon.jsonl.gz")}
    csv_name = "TLA-lemmata-Wikidata-2024.csv"
    for n in ("vocabulary.zip", csv_name):
        assert d.file_hash(MATERIAL / n) == rec["upstream"][n]["sha256"]
    with (MATERIAL / csv_name).open(newline="") as f:
        csv = list(DictReader(f))
    with ZipFile(MATERIAL / "vocabulary.zip") as z:
        entries = json.loads(z.read(MEMBER))
    refs_checked = Counter()
    for lemma, item in lex.items():
        for e in item["entries"][EDITIONS[0]]:
            r = csv[e["row"]]
            assert r["tlaID"] == lemma and r["wikidataID"] == e["wikidata"]
            assert e["senses"] == (
                [r["senses"]]
                if r["sensesLanguage"] == "DE" and r["senses"].strip()
                else []
            )
            refs_checked[EDITIONS[0]] += 1
        for e in item["entries"][EDITIONS[1]]:
            r = entries[e["row"]]
            assert r["_id"] == lemma and e["revision"] == r["_rev"]
            assert e["senses"] == [
                t["value"]
                for t in (r.get("translations") or {}).get("translations", [])
                if t.get("lang") == "de" and (t.get("value") or "").strip()
            ]
            refs_checked[EDITIONS[1]] += 1
    del entries
    occurrences = iter(d.records(OUT / "occurrences.jsonl.gz"))
    bank = d.train_palette()
    total = 0
    wording = 0
    whole = 0
    pos_counts = Counter()
    sources = {}
    for name in ("earlier_egyptian", "late_egyptian"):
        file = "tla_" + name + ".jsonl"
        path = next(
            p
            for p in (
                d.ROOT / "data/etym/raw" / file,
                d.ROOT / "artifacts/tla_translation_data/upstream" / file,
            )
            if p.is_file()
        )
        sources[name] = path
    from contextlib import ExitStack

    with ExitStack() as stack:
        cursors = {
            k: enumerate(stack.enter_context(p.open("rb"))) for k, p in sources.items()
        }
        for train, row in zip(d.train(), d.records(OUT / "rows.jsonl.gz"), strict=True):
            assert train.id == row["id"] and train.component == row["component"]
            i, line = next(cursors[row["corpus"]])
            while i < row["row"]:
                i, line = next(cursors[row["corpus"]])
            assert i == row["row"]
            raw = json.loads(line)
            assert row["source_text"] == raw["hieroglyphs"] and all(
                raw[k] == v for k, v in row["fields"].items()
            )
            # Independent flat position scan on physical keys, with exactly one white cell between words.
            flat = []
            for j, w in enumerate(train.source):
                if j:
                    flat.append(None)
                flat.extend(w)
            n = 0
            j = 0
            qualified = 0
            while j < len(flat):
                if flat[j] is None:
                    j += 1
                    continue
                end = j + 1
                while end < len(flat) and flat[end] is not None:
                    end += 1
                o = next(occurrences)
                assert (o["id"], o["position"], o["start"], o["end"]) == (
                    train.id,
                    n,
                    j,
                    end,
                )
                assert tuple(flat[j:end]) == forms[o["form"]] and all(
                    d.H(bank[h]) == h for h in flat[j:end]
                )
                assert (
                    raw["lemmatization"].split()[n]
                    == o["lemma_id"] + "|" + o["lemma_form"]
                )
                for k, f in (
                    ("transliteration", "transliteration"),
                    ("upos", "UPOS"),
                    ("grammatical_gloss", "glossing"),
                ):
                    assert o[k] == raw[f].split()[n]
                assert lex[o["lemma_id"]]["chosen"] == o["dictionary"]
                if o["dictionary"]:
                    qualified += 1
                pos_counts[o["upos"]] += 1
                n += 1
                j = end
            assert row["counts"] == [n] * 5 and row["aligned"]
            total += n
            wording += qualified
            whole += qualified == n
    assert next(occurrences, None) is None
    assert (total, wording, whole) == tuple(
        rec["totals"][k]
        for k in ("strong_positions", "either_positions", "either_complete_rows")
    )
    return dict(
        receipt_sha256=expected,
        code_sha256=d.file_hash(__file__),
        word_and_annotation_addresses=total,
        external_dictionary_record_addresses=refs_checked,
        strict_lexical_positions=wording,
        fully_covered_training_rows=whole,
        train_upos_counts=pos_counts,
    )


if __name__ == "__main__":
    res = recount()
    p = OUT.parent / "tla_lexical_supervision_recount.json"
    p.write_bytes((json.dumps(res, indent=2) + "\n").encode())
    print(d.file_hash(p))
