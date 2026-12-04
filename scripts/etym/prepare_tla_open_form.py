"""Qualify the frozen reading FIT and enroll both earlier source-only phrase cohorts."""

from collections import Counter, defaultdict
from io import BytesIO
import json
import re
from tempfile import TemporaryDirectory
from pathlib import Path

from PIL import Image

from scripts.etym import tla_open_form_data as d
from scripts.etym import tla_translation_data as n
from scripts.etym import tla_word_reading_data as old
from scripts.etym import tla_phrase_translation_data as phrase
from scripts.etym.prepare_tla_translation import ledger, write, original

ASMT = n.ROOT / "references/evidence/tla_phrase_assessment/reservation.json"
HISTORICAL = phrase.PUBLIC / "postfreeze_overlap.json"
PINS = {
    ASMT: "8f616e411fbb09edf5c31847367fde725c77fab685e5f427c559493378f37a63",
    old.RECEIPT: "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6",
    phrase.RECEIPT: "10c1f8ad74ec8c10029d66bec8c6c35358dde12caf49b104393d732a9eac1a4d",
    HISTORICAL: "fe23f95900045e52e02a1510117f80df3ee200df170d9ddf94cc5d04c6c65f6a",
}


def signature(seq):
    return n.H(n.dump(seq))


def raw_sources(series, expected, wanted):
    p = original(f"tla_{series}.jsonl")
    n.check(n.file_hash(p) == expected, "Publisher file digest")
    with p.open("rb") as f:
        offset = 0
        for i, line in enumerate(f):
            if i in wanted:
                # Decode precisely the first value. Held linguistic fields stay unopened.
                m = re.match(
                    rb'\s*\{\s*"hieroglyphs"\s*:\s*("(?:[^"\\]|\\.)*")\s*[,}]', line
                )
                n.check(m is not None, "Initial hieroglyphs field absent")
                yield (
                    i,
                    json.loads(m[1]),
                    {"offset": offset, "length": len(line), "record_sha256": n.H(line)},
                )
            offset += len(line)


def fit_inventory():
    forms, lemmas = defaultdict(set), defaultdict(set)
    freq = Counter()
    sequences, components, fit_source, line_ids, tuples, signs = (
        set(),
        set(),
        {},
        set(),
        set(),
        set(),
    )
    fields = ("lemma_id", "transliteration", "upos", "grammatical_gloss")
    fitfile = old.checked("fit.jsonl.gz")
    for r in n.records(fitfile):
        seq = n.words(r["source"])
        n.check(
            signature(seq) == r["source_sha256"] and r["id"] not in line_ids,
            "FIT source mismatch",
        )
        line_ids.add(r["id"])
        components.add(r["component"])
        sequences.add(r["source_sha256"])
        fit_source[r["id"]] = r["source_sha256"]
        for w, a in zip(r["words"], r["labels"], strict=True):
            form = seq[w["word"]]
            n.check(
                form and w["id"] == a["id"] and signature(form) == w["form_sha256"],
                "FIT occurrence mismatch",
            )
            lid = a["lemma_id"]
            forms[form].add(lid)
            lemmas[lid].add(form)
            freq[form] += 1
            signs.update(form)
            tuples.add(tuple(a[field] for field in fields))
    n.check(len(line_ids) == 12549 and freq.total() == 64522, "Changed reader FIT")
    fit_stats = {
        "lines": len(line_ids),
        "components": len(components),
        "positions": freq.total(),
        "sign_tiles": len(signs),
        "distinct_spelling": len(forms),
        "distinct_lemma": len(lemmas),
        "distinct_analysis_tuple": len(tuples),
        "spelling_lemma_pairs": sum(map(len, forms.values())),
        "unique_line_surfaces": len(sequences),
        "number_of_lemma_ids_per_spelling": Counter(map(len, forms.values())),
        "number_of_spellings_per_lemma_id": Counter(map(len, lemmas.values())),
        "positions_on_multi_lemma_forms": sum(
            n for f, n in freq.items() if len(forms[f]) > 1
        ),
        "lemma_ids_with_multiple_spellings": sum(len(v) > 1 for v in lemmas.values()),
        "positions_on_multi_spelling_lemmas": sum(
            1
            for r in n.records(fitfile)
            for a in r["labels"]
            if len(lemmas[a["lemma_id"]]) > 1
        ),
    }
    return forms, signs, sequences, components, fit_source, fit_stats


def spans(rid, seq, png, forms, signs):
    out, start = [], 0
    with Image.open(BytesIO(png)) as im:
        for slot, w in enumerate(seq):
            if w:
                img = d.chip(im, start, start + len(w))
                n.check(n.read(img) == (w,), "Word PNG does not decode to source slot")
                out.append(
                    {
                        "id": f"{rid}/word/{slot}",
                        "position": len(out),
                        "word": slot,
                        "start": start,
                        "end": start + len(w),
                        "form_sha256": signature(w),
                        "oov": w not in forms,
                        "unseen_sign_cells": sum(k not in signs for k in w),
                        "focal_png": n.H(img),
                    }
                )
            start += len(w) + 1
    return out


def prepare():
    for p, sha in PINS.items():
        n.check(n.file_hash(p) == sha, "Wrong upstream release " + str(p))
    forms, signs, train_lines, fit_components, fit_source, stats = fit_inventory()
    original_shas = json.loads(phrase.RECEIPT.read_bytes())["source_originals"]
    reserved = json.loads(ASMT.read_bytes())["cases"]
    history = json.loads(HISTORICAL.read_bytes())
    result, ledgers, all_lines, all_comps = (
        {},
        {},
        set(train_lines),
        set(fit_components),
    )
    sources = dict(fit_source)
    for split, count in (("dev", 253), ("test", 269)):
        source_forms, oov_forms, components, sources_here = set(), set(), set(), set()
        tally, rows = Counter(), []
        upstream = phrase.roster(split)
        for r, img, case in zip(
            upstream, phrase.inputs(split), reserved[split], strict=True
        ):
            n.check(
                (r["id"], r["component"], r["png_sha256"])
                == (case["id"], case["component"], case["source"]),
                "Independent roster mismatch",
            )
            seq = n.read(img.png)
            sig = signature(seq)
            n.check(
                seq == img.source
                and sig not in all_lines
                and img.component not in all_comps
                and img.id not in sources
                and img.id == f"tla:{img.corpus}:{img.row}",
                "Overlap or wrong address",
            )
            sources[img.id] = sig
            sources_here.add(sig)
            components.add(img.component)
            positions = spans(img.id, seq, img.png, forms, signs)
            for w in positions:
                source_forms.add(w["form_sha256"])
                if w["oov"]:
                    oov_forms.add(w["form_sha256"])
                tally["positions"] += 1
                tally["oov"] += w["oov"]
                tally["oov_with_unseen_sign"] += w["unseen_sign_cells"] > 0
                tally["unseen_sign_occurrences"] += w["unseen_sign_cells"]
            tally["lines_with_oov"] += any(w["oov"] for w in positions)
            tally["previous_structure_dev_lines"] += r["prior_structural_dev"]
            rows.append(
                {
                    k: r[k]
                    for k in (
                        "id",
                        "corpus",
                        "row",
                        "component",
                        "png_sha256",
                        "archive",
                        "member",
                        "prior_structural_dev",
                    )
                }
                | {"source_sha256": sig, "words": positions}
            )
        n.check(
            len(rows) == count == len(sources_here), "Incomplete original phrase cohort"
        )
        old_overlap = history["splits"][split]["earlier_reference_intersections"][
            "all"
        ]["fit_12712"]
        n.check(
            old_overlap == {"source_overlap": 0, "target_overlap": 0},
            "Unqualified whole-surface split",
        )
        result[split] = {
            "lines": len(rows),
            "components": len(components),
            **tally,
            "forms": len(source_forms),
            "oov_forms": len(oov_forms),
            "out_of_fit_whole_source_overlap": 0,
            "whole_german_target_overlap_with_superset_fit_from_prior_seal": old_overlap[
                "target_overlap"
            ],
        }
        ledgers[split] = rows
        all_lines.update(sources_here)
        all_comps.update(components)
    addresses = {}
    for series, sha in original_shas.items():
        wants = {
            int(rid.rsplit(":", 1)[1])
            for rid in sources
            if rid.startswith(f"tla:{series}:")
        }
        for i, text, address in raw_sources(series, sha, wants):
            rid = f"tla:{series}:{i}"
            n.check(
                signature(n.encode(text, "source")) == sources[rid],
                "Original source image differs",
            )
            addresses[rid] = address
    n.check(addresses.keys() == sources.keys(), "Missing original source record")
    for rs in ledgers.values():
        for r in rs:
            r["publisher_address"] = addresses[r["id"]]
    d.PUBLIC.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=d.PUBLIC) as tmp:
        stage = Path(tmp)
        for split in d.SPLITS:
            ledger(stage / (split + ".sources.jsonl.gz"), ledgers[split])
        bindings = list(PINS) + [
            d.PROTOCOL,
            Path(d.__file__),
            Path(__file__),
            Path(phrase.__file__),
            Path(old.__file__),
            Path(n.__file__),
            old.checked("fit.jsonl.gz"),
            old.checked("fit.ink.gz"),
            old.checked("fit.dictionary.json.gz"),
        ]
        receipt = {
            "bindings": {str(p.relative_to(n.ROOT)): n.file_hash(p) for p in bindings},
            "publisher_sha256": original_shas,
            "fit": stats,
            "splits": result,
            "original_sources_authenticated": len(addresses),
            "image_archives": json.loads(phrase.RECEIPT.read_bytes())["archive_sha256"],
            "files": {p.name: n.file_hash(p) for p in sorted(stage.iterdir())},
        }
        write(stage / "preparation.json", receipt)
        for name in [*receipt["files"], "preparation.json"]:
            (stage / name).replace(d.PUBLIC / name)
    return receipt


if __name__ == "__main__":
    print(json.dumps(prepare()["splits"], indent=2))
