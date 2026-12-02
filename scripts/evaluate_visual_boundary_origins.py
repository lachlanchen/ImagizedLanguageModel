"""CPU transfer on fresh dictionary pages. Run with -m and either prepare or emit.

prepare authenticates the exclusion sets, counts renderable families, and seals the
first 48 pages. emit consumes that receipt and publishes a 24-case masked panel.
The public receipts contain locators, attribution and hashes. Private PNG archives
and their exact readbacks sit next to blind.json and its separate ledger.json.
"""

import argparse
from collections import Counter
import fcntl
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile

if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from scripts.evaluate_visual_clause_split import (
    Pictures, Readback, as_png, check, digest, file_hash, grouped_picture, groups_from_png,
    load, picture, raster, read_runs, tokens, write_json,
)
from scripts.natural_reason_data import QUESTION, ROOT, glyph, page

DATA = ROOT / "datasets/ilm_etym"
SHARD = DATA / "en/etymology_text_00.jsonl.gz"
LOCATORS = DATA / "origin_reasons/locators.jsonl"
FIT_ROWS = ROOT / "artifacts/visual_clause_split/training/rows.jsonl.gz"
TRAIN = ROOT / "data/wiki_split_source/train.tsv.zip"
WORK = ROOT / "artifacts/visual_boundary_origins"
PUBLIC = ROOT / "references/evidence/visual_boundary_origins"
PROTOCOL = ROOT / "references/visual_boundary_origin_transfer_protocol.md"
PINS = {
    PROTOCOL: "5c1a24028da21f924277fb943db2b5267eecb8b3476a33be62816ecaa09bec0c",
    SHARD: "86aa4cfe5b478a2025b958a9c8b7de19dacf43da32ac25e5e716e11349dbbb9e",
    LOCATORS: "a2358749b9456e7917a1d052c9749cd28a3eebbfa479e2188b9139700b6bd350",
    FIT_ROWS: "e428d792942df058e275119aea9f89cfaf4df3f94ebc3ee1ad7897b37a8ee521",
    TRAIN: "42234243209fbb8f11405372284d634728faf47eafd5799cefb932c06c7b3a54",
}
PREFIX = "origin-boundary-transfer-1|"
CUES = ("because", "named after", "named for", "so called", "so named", "in reference to",
        "in allusion to", "referring to")
MARK = re.compile(r"\b(?:" + "|".join(CUES) + r")\b", re.I)
ARMS = ("reader", "literal", "learned")


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def text_sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def wiki_exclusions():
    with gzip.open(FIT_ROWS, "rt") as f:
        by_index = {r["release_row"]: r["family"] for r in map(json.loads, f)}
    if len(by_index) != 100_000:
        raise ValueError("Incomplete WikiSplit fit ledger")
    hashes = set()
    checked = 0
    with ZipFile(TRAIN) as z, z.open("train.tsv") as f:
        for i, line in enumerate(f, 1):
            if i in by_index:
                source = line[:line.index(b"\t")].decode("utf-8")
                if text_sha(" ".join(source.casefold().split())) != by_index[i]:
                    raise ValueError(f"Wrong training source at release row {i}")
                hashes.add(text_sha(norm(source)))
                checked += 1
                if checked == len(by_index):
                    break
    if checked != len(by_index):
        raise ValueError("WikiSplit source archive ended early")
    return hashes, checked


@lru_cache(maxsize=None)
def visible(ch):
    try:
        return any(glyph(ch))
    except ValueError:
        return False


def candidates():
    with LOCATORS.open() as f:
        previous = [(norm(r["head"]), r["source_sha"]) for r in map(json.loads, f)]
    if len(previous) != 826:
        raise ValueError("Incomplete prior reason exclusions")
    heads, paras = map(set, zip(*previous))
    wiki, checked = wiki_exclusions()
    prior_norm, recovered = set(), set()
    rows, counts = [], Counter()
    with gzip.open(SHARD, "rt", encoding="utf-8") as f:
        for index, r in enumerate(map(json.loads, f)):
            counts["release_rows"] += 1
            source, head = r["text"], r["word"]
            raw = text_sha(source)
            if raw in paras:
                prior_norm.add(text_sha(norm(source)))
                recovered.add(raw)
            if not 15 <= len(source.split()) <= 80:
                continue
            # Match the actual English words, allowing inter-word whitespace.
            if not MARK.search(" ".join(source.split())):
                continue
            counts["length_and_cue"] += 1
            key, prose = norm(head), norm(source)
            rows.append((text_sha(PREFIX + key + "\n" + prose), index, key, text_sha(prose),
                         head, source, raw, r.get("etymology_number")))
    if recovered != paras:
        raise ValueError("Prior reason paragraphs missing from public source")
    seen, selected = set(), []
    for rank, index, key, para, head, source, raw, sense in sorted(rows):
        if key in heads:
            counts["prior_head"] += 1
        elif para in prior_norm:
            counts["prior_paragraph"] += 1
        elif para in wiki:
            counts["wikisplit_source"] += 1
        elif not key or not all(visible(c) for c in set(head + source) if not c.isspace()):
            counts["unrenderable"] += 1
        elif key in seen:
            counts["repeated_eligible_head"] += 1
        else:
            seen.add(key)
            if len(selected) < 48:
                selected.append(dict(case=f"origin/{len(selected):03d}", release_row=index,
                                     head=head, source=source, sense=sense, source_sha256=raw,
                                     normalized_source_sha256=para, normalized_head_sha256=text_sha(key),
                                     order_sha256=rank))
    counts.update(eligible_distinct_heads=len(seen), prior_records=len(previous),
                  prior_distinct_heads=len(heads), prior_distinct_paragraphs=len(prior_norm),
                  wiki_rows_verified=checked, wiki_distinct_normalized_sources=len(wiki))
    if len(selected) != 48:
        raise ValueError(f"Insufficient eligible families: {len(selected)}")
    return selected, dict(counts)


def verify_receipt(path):
    receipt = load(path)
    for name, expected in receipt["files"].items():
        check(WORK / name, expected)
    return receipt


def publish(stage, private, name, receipt):
    receipt["files"] = {f: file_hash(stage / f) for f in private}
    write_json(stage / name, receipt)
    for f in private:
        (stage / f).replace(WORK / f)
    (stage / name).replace(PUBLIC / name)


def check_page(blob, row):
    lines = read_runs(raster(blob))
    if (lines[0] != tokens(row["head"])
            or [w for line in lines[1:] for w in line] != tokens(row["source"])):
        raise ValueError(f"Whole-page readback failed for {row['case']}")


def prepare(stage):
    for path, expected in PINS.items():
        check(path, expected)
    if (PUBLIC / "sources.json").exists():
        return verify_receipt(PUBLIC / "sources.json")["counts"]
    rows, counts = candidates()
    print(f"Confirmed {counts['eligible_distinct_heads']} renderable distinct heads after exclusions.", flush=True)
    manifest = load(DATA / "MANIFEST.json")
    card = manifest["files"]["en/etymology_text_00.jsonl.gz"]
    if card["sha256"] != PINS[SHARD] or card["records"] != counts["release_rows"]:
        raise ValueError("Source release disagrees with manifest")
    question = as_png(picture(tokens(QUESTION)))
    if groups_from_png(question) != [tokens(QUESTION)]:
        raise ValueError("Question PNG did not round-trip")
    with ZipFile(stage / "inputs.zip", "w") as archive:
        pics = Pictures(archive)
        pics.put("question.png", question)
        for row in rows:
            blob = as_png(page(row))
            check_page(blob, row)
            row["member"] = pics.put(row["case"] + "/page.png", blob)
            row["page_sha256"] = digest(blob)
    write_json(stage / "inputs.json", rows)
    receipt = dict(
        protocol_sha256=PINS[PROTOCOL], script_sha256=file_hash(Path(__file__)), counts=counts,
        release=dict(name=manifest["name"], version=manifest["version"], built=manifest["built"],
                     manifest_sha256=file_hash(DATA / "MANIFEST.json"), shard=card,
                     upstream=load(DATA / "sources.json")["kaikki_en.jsonl"],
                     attribution="Wiktionary contributors via Wiktextract and Kaikki, CC BY-SA 4.0",
                     card="datasets/ilm_etym/README.md"),
        pins={str(p.relative_to(ROOT)): h for p, h in PINS.items()},
        order_prefix=PREFIX, normalization="NFKC, casefold, split/join whitespace",
        order_key="prefix + normalized headword + newline + normalized source, SHA256; release row breaks exact ties",
        release_row_base=0, cues=CUES, prior_linked_families=load(DATA / "origin_reasons/counts.json")["families"],
        question=QUESTION, question_member="question.png", question_sha256=digest(question),
        source_roster=[{k: v for k, v in r.items() if k != "source"} for r in rows],
    )
    publish(stage, ("inputs.json", "inputs.zip"), "sources.json", receipt)
    return counts


def answer_png(groups):
    if not groups or groups == [[]]:
        return as_png(picture([]))
    return as_png(grouped_picture(groups))


def read_answer(blob):
    lines = read_runs(raster(blob))
    if not any(lines):
        return []
    return groups_from_png(blob)


def emit(stage):
    from ilm.visual_lm.clause_boundary import ClauseBoundaryWriter
    from ilm.visual_lm.reason_passage import PassageReader
    import torch

    torch.set_num_threads(2)
    sealed = verify_receipt(PUBLIC / "sources.json")
    check(PROTOCOL, sealed["protocol_sha256"])
    if (PUBLIC / "emissions.json").exists():
        return verify_receipt(PUBLIC / "emissions.json")["counts"]
    rows = load(WORK / "inputs.json")
    if len(rows) != 48 or [r["order_sha256"] for r in rows] != [r["order_sha256"] for r in sealed["source_roster"]]:
        raise ValueError("Sealed source cohort mismatch")
    model = ROOT / "models/visual_clause_boundary"
    passage = ROOT / "models/visual_reason_passage/contextual.npz"
    fit = load(ROOT / "references/evidence/visual_clause_boundary/fit.json")
    reader_fit = load(ROOT / "references/evidence/visual_reason_passage_v1/fit.json")
    weights = {passage: reader_fit["arms"]["contextual"], model / "boundary.safetensors": fit["weights"],
               model / "config.json": fit["model_config"], model / "operations.zip": fit["literal_bank"]}
    for p, h in weights.items():
        check(p, h)
    reader = PassageReader(passage)
    writers = {arm: ClauseBoundaryWriter(model, arm) for arm in ARMS[1:]}
    decoder = Readback([{"text": r["source"] + " " + r["head"]} for r in rows] + [{"text": QUESTION}])
    ledger, masked, unique_ids = [], [], set()
    counts = Counter()
    for arm in ARMS[1:]:
        counts[arm + "_split"] = counts[arm + "_no_split"] = 0
    with ZipFile(WORK / "inputs.zip") as inputs, ZipFile(stage / "emissions.zip", "w") as out:
        pics = Pictures(out)
        question = inputs.read("question.png")
        if digest(question) != sealed["question_sha256"] or decoder.decode(read_answer(question), QUESTION) != [QUESTION]:
            raise ValueError("Sealed question readback failed")
        for i, row in enumerate(rows):
            case, source, head = row["case"], row["source"], row["head"]
            page_blob = inputs.read(row["member"])
            if digest(page_blob) != row["page_sha256"]:
                raise ValueError("Page PNG differs from roster")
            check_page(page_blob, row)
            lines = read_runs(raster(page_blob))
            head_opt, source_opt = decoder.decode([lines[0], sum(lines[1:], [])], head + " " + source)
            if [head_opt, source_opt] != [" ".join(s.split()) for s in (head, source)]:
                raise ValueError("Whole-page spelling readback failed")
            selected, (lo, hi) = reader.answer(raster(page_blob), raster(question))
            if selected != sum(lines[1:], [])[lo:hi+1]:
                raise ValueError("Reader output differs from its selected source pixels")
            intermediate = answer_png([selected])
            passage_member = pics.put(case + "/passage.png", intermediate)
            if read_answer(intermediate) != ([selected] if selected else []):
                raise ValueError("Intermediate reader PNG readback failed")
            arms, choices = {}, {}
            for arm in ARMS:
                if arm == "reader":
                    groups, meta = ([selected] if selected else []), {}
                else:
                    groups, meta = writers[arm].answer(raster(intermediate))
                    counts[arm + ("_split" if meta["split"] else "_no_split")] += 1
                blob = answer_png(groups)
                actual = read_answer(blob)
                if actual != (groups if any(groups) else []):
                    raise ValueError("Native answer PNG changed a group or word")
                spelling = decoder.decode(actual, source)
                if answer_png([tokens(s) for s in spelling]) != blob:
                    raise ValueError("Exact answer spelling did not reproduce PNG")
                if arm == "reader" and blob != intermediate:
                    raise ValueError("Reader baseline differs from intermediate")
                name = pics.put(f"{case}/{arm}.png", blob)
                ident = text_sha("masked-origin-answer-1|" + case + "|" + digest(blob))[:20]
                if ident in choices and choices[ident] != spelling:
                    raise ValueError("Choice hash collision")
                choices[ident] = spelling
                arms[arm] = dict(id=ident, member=name, png=digest(blob), readback=spelling, decision=meta)
            if unique_ids.intersection(choices) or len(choices) != len({a["png"] for a in arms.values()}):
                raise ValueError("Mask failed to preserve original distinct outputs")
            unique_ids.update(choices)
            counts["cases"] += 1
            counts["distinct_outputs_within_cases"] += len(choices)
            counts["arm_outputs"] += len(arms)
            ledger.append(dict(case=case, source_png=row["page_sha256"], passage_member=passage_member,
                               passage_sha256=digest(intermediate), source_word_span_inclusive=[int(lo), int(hi)], arms=arms))
            if i < 24:
                masked.append(dict(case=case, head=head_opt, source=source_opt, question=QUESTION,
                                   choices=dict(sorted(choices.items()))))
        image_hashes = pics.hashes
    with ZipFile(stage / "emissions.zip") as archive:
        if len(image_hashes) != 48 * 4 or archive.namelist() != list(image_hashes):
            raise ValueError("Archive coverage failure")
        for name, expected in image_hashes.items():
            if digest(archive.read(name)) != expected:
                raise ValueError(f"Bad archived PNG at {name}")
    counts.update(masked_cases=len(masked), masked_choices=sum(len(r["choices"]) for r in masked),
                  source_pngs=len(rows), question_pngs=1, intermediate_pngs=len(rows), answer_pngs=48*3)
    write_json(stage / "ledger.json", ledger)
    write_json(stage / "blind.json", masked)
    receipt = dict(
        protocol_sha256=PINS[PROTOCOL], script_sha256=file_hash(Path(__file__)),
        source_receipt_sha256=file_hash(PUBLIC / "sources.json"), counts=dict(counts),
        arms=dict(reader="unchanged contextual passage", literal="contextual passage then literal boundary",
                  learned="contextual passage then learned boundary"), device="cpu", threads=torch.get_num_threads(),
        models={str(p.relative_to(ROOT)): h for p, h in weights.items()},
        private_dir=str(WORK.relative_to(ROOT)), question=QUESTION, requested_sentences=2,
        mask="first 24 in source order, one choice per distinct PNG within source, IDs sorted",
        png_sha256=image_hashes,
    )
    publish(stage, ("emissions.zip", "ledger.json", "blind.json"), "emissions.json", receipt)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "emit"])
    args = parser.parse_args()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    fd = os.open(WORK, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with TemporaryDirectory(dir=WORK) as tmp:
            result = (prepare if args.phase == "prepare" else emit)(Path(tmp))
            print(json.dumps(result, sort_keys=True))
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
