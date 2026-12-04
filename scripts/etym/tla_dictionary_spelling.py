"""The 2018 TLA dictionary's directly encoded, document-addressed editorial spellings."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from io import TextIOWrapper
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.etym import tla_document_source as catalog
from scripts.etym import tla_translation_data as native
from scripts.etym import tla_word_reading_data as fit
from scripts.etym.prepare_tla_translation import gz, ledger, write

ROOT = native.ROOT
OUT = ROOT / "references/evidence/tla_dictionary_spelling"
RECEIPT = OUT / "preparation.json"
PROTOCOL = ROOT / "references/tla_dictionary_spelling_protocol.md"
ARCHIVE = ROOT / "artifacts/tla_lexical_supervision/vocabulary.zip"
ZIP_SHA = "886bfd30d81e73bdd0158caa4eb94f9c047eca02ffac4c1a930e170e7265ce5a"
MEMBER = "aaew_wlist.json"
MEMBER_SHA = "62c4103b0887c0b039a3bb691a9b052348fcc473f8aff08d25d4eccf0ba2da16"
FIT_SHA = "6be47b137ac8a54a4db587ab2bf62fa9b06d8de14a4f586e078a2b2ec5b72187"
FIT_RECEIPT = "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6"
LANG = "source"


@lru_cache(maxsize=8192)
def character(code):
    if isinstance(code, str) and len(code) == 1 and 0x13000 <= ord(code) <= 0x1342F:
        try:
            native.chip(LANG, code)
        except ValueError:
            return None
        return code
    return catalog.sign(code)


def word_graph(word):
    graphics = word.get("graphics") or []
    if catalog.kind(word) != "BTSWord":
        return "other_word_class", None, None
    if not graphics:
        return "missing_graphics", None, None
    if any(catalog.kind(g) != "BTSGraphic" for g in graphics):
        return "other_graphic_class", None, None
    if any(g.get("ignored") for g in graphics):
        return "ignored_graphic", None, None
    codes = [g.get("code") for g in graphics]
    if any(not isinstance(c, str) or not c for c in codes):
        return "missing_code", None, None
    chars = [character(c) for c in codes]
    if None in chars:
        return "unsupported_code", None, None
    orders = [g.get("innerSentenceOrder") for g in graphics]
    if all("innerSentenceOrder" not in g for g in graphics):
        order = "singleton" if len(codes) == 1 else "stored_list"
    elif all(catalog.integer(x) for x in orders) and all(
        a < b for a, b in zip(orders, orders[1:])
    ):
        order = "explicit_singleton" if len(codes) == 1 else "explicit_increasing"
    else:
        return "uncertain_order", None, None
    return "renderable", order, "".join(chars)


def record(raw, i, bank, schema):
    words = raw.get("words") or []
    base = dict(
        row=i,
        lemma_id=raw.get("_id"),
        name=raw.get("name"),
        owner=raw.get("owner"),
        revision=raw.get("_rev"),
        state=raw.get("state"),
        revision_state=raw.get("revisionState"),
        entry_class=catalog.kind(raw),
        word_count=len(words),
        word_class=raw.get("type"),
        word_subclass=raw.get("subtype"),
        relations=[
            {"type": r.get("type"), "target": r.get("objectId")}
            for r in raw.get("relations", [])
        ],
        translations=[
            {k: t.get(k) for k in ("lang", "value")}
            for t in (raw.get("translations") or {}).get("translations", [])
        ],
    )
    schema["entry_fields"].update(raw.keys())
    schema["entry_classes"][base["entry_class"]] += 1
    schema["states"][str((base["state"], base["revision_state"]))] += 1
    schema["word_counts"][len(words)] += 1
    schema["relation_types"].update(str(r["type"]) for r in base["relations"])
    stack = list((raw.get("passport") or {}).get("children", []))
    while stack:
        node = stack.pop()
        schema["passport_types"][str(node.get("type"))] += 1
        stack.extend(node.get("children", []))
    for w in words:
        schema["word_fields"].update(w.keys())
        schema["word_classes"][catalog.kind(w)] += 1
        for g in w.get("graphics", []):
            schema["graphic_fields"].update(g.keys())
            schema["graphic_classes"][catalog.kind(g)] += 1
            c = g.get("code")
            if not isinstance(c, str) or not character(c):
                schema["unmapped_codes"][str(c)] += 1
            elif len(c) == 1 and 0x13000 <= ord(c) <= 0x1342F:
                schema["input_code_kind"]["native_unicode"] += 1
            else:
                schema["input_code_kind"]["gardiner"] += 1
    base["keys"] = None
    base["form_sha256"] = None
    if base["entry_class"] != "BTSLemmaEntry":
        status = "other_entry_class"
    elif not isinstance(base["lemma_id"], str) or not base["lemma_id"]:
        status = "missing_id"
    elif len(words) != 1:
        status = "multiple_word_objects" if words else "no_word_object"
    else:
        w = words[0]
        status, order, chars = word_graph(w)
        base.update(
            word_index=0,
            word_id=w.get("_id"),
            wChar=w.get("wChar"),
            raw_codes=[g.get("code") for g in w.get("graphics", [])],
            orders=[g.get("innerSentenceOrder") for g in w.get("graphics", [])],
            order_kind=order,
            unicode=chars,
        )
        if chars is not None:
            schema["all_renderable_by_state"][
                str((base["state"], base["revision_state"]))
            ] += 1
            if (base["state"], base["revision_state"]) == ("active", "published"):
                keys = native.encode(chars, LANG, bank)[0]
                base["keys"] = keys
                base["form_sha256"] = native.H(native.dump(keys))
                status = "strict"
            else:
                status = "unpublished_or_inactive"
    base["status"] = status
    return base


def build():
    native.check(catalog.digest(ARCHIVE) == ZIP_SHA, "Source deposit mismatch")
    native.check(
        catalog.digest(native.FONTS[LANG]) == catalog.FONT_SHA[LANG], "Font mismatch"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    schema, count, orders, bank, mapping = (
        defaultdict(Counter),
        Counter(),
        Counter(),
        {},
        defaultdict(set),
    )
    ids, strict_ids, strict_surfaces, known_signs = set(), set(), set(), set()
    members, examples, owners = {}, {}, Counter()
    name_disagreement = 0
    with TemporaryDirectory(dir=OUT) as tmp, ZipFile(ARCHIVE) as z:
        stage = Path(tmp)
        for member in z.namelist():
            with z.open(member) as f:
                members[member] = {
                    "sha256": catalog.stream_digest(f),
                    "bytes": z.getinfo(member).file_size,
                }
        native.check(members[MEMBER]["sha256"] == MEMBER_SHA, "Changed word list")
        with z.open("aaew_ths.json") as f, TextIOWrapper(f) as text:
            classes = Counter(catalog.kind(r) for r in catalog.documents(text))
            members["aaew_ths.json"]["classes"] = classes

        def stream():
            nonlocal name_disagreement
            with z.open(MEMBER) as f, TextIOWrapper(f) as text:
                for i, r in enumerate(catalog.documents(text)):
                    row = record(r, i, bank, schema)
                    ident = row["lemma_id"]
                    native.check(
                        ident not in ids and ident,
                        "Missing or duplicate lemma record ID",
                    )
                    ids.add(ident)
                    count[row["status"]] += 1
                    examples.setdefault(row["status"], {"row": i, "lemma_id": ident})
                    if row["status"] == "strict":
                        keys = row["keys"]
                        mapping[keys].add(ident)
                        strict_ids.add(ident)
                        strict_surfaces.add(row["unicode"])
                        known_signs.update(keys)
                        owners[str(row["owner"])] += 1
                        orders[row["order_kind"]] += 1
                        name_disagreement += row["name"] != row["wChar"]
                    yield row

        ledger(stage / "records.jsonl.gz", stream())
        gz(stage / "tiles.bin.gz", (bank[key] for key in sorted(known_signs)))
        groups = Counter(len(v) for v in mapping.values())
        repeated = sorted(
            (sorted(v) for v in mapping.values() if len(v) > 1),
            key=lambda r: (-len(r), r),
        )
        result = dict(
            license=catalog.CREDIT,
            archive_sha256=ZIP_SHA,
            member=MEMBER,
            members=members,
            bindings={
                str(p.relative_to(ROOT)): catalog.digest(p)
                for p in (
                    PROTOCOL,
                    Path(__file__),
                    Path(catalog.__file__),
                    Path(native.__file__),
                )
            },
            source_font_sha256=catalog.FONT_SHA[LANG],
            rows=len(ids),
            exact_ids=len(ids),
            status=count,
            order=orders,
            strict_lemma_ids=len(strict_ids),
            strict_ink_forms=len(mapping),
            strict_unicode_forms=len(strict_surfaces),
            strict_ink_tiles=len(known_signs),
            strict_form_lemma_pairs=sum(map(len, mapping.values())),
            strict_multi_id_forms=sum(n for k, n in groups.items() if k > 1),
            strict_ids_on_multi_id_forms=len({i for v in repeated for i in v}),
            ids_per_ink_form=groups,
            strict_record_owner=owners,
            strict_name_differs_from_wChar=name_disagreement,
            examples=examples,
            schema=schema,
            files={p.name: catalog.digest(p) for p in sorted(stage.iterdir())},
        )
        write(stage / "preparation.json", result)
        for fname in [*result["files"], "preparation.json"]:
            (stage / fname).replace(OUT / fname)
    return result


def sealed(name):
    p = OUT / name
    native.check(
        catalog.digest(p) == json.loads(RECEIPT.read_bytes())["files"][name],
        "Dictionary asset mismatch",
    )
    return p


def records():
    """All publisher word-list records including failures in source array order."""
    for row in native.records(sealed("records.jsonl.gz")):
        if row["keys"] is not None:
            row["keys"] = tuple(row["keys"])
        yield row


def entries():
    """Only active and published, directly renderable headword spellings."""
    for row in records():
        if row["status"] == "strict":
            yield row


def palette():
    bank = {}
    with gzip.open(sealed("tiles.bin.gz"), "rb") as f:
        for tile in iter(lambda: f.read(1024), b""):
            native.check(
                len(tile) == 1024 and tile != native.WHITE, "Invalid dictionary tile"
            )
            bank[native.H(tile)] = tile
    return bank


def compare(sha):
    native.check(catalog.digest(RECEIPT) == sha, "Wrong pre-comparison dictionary seal")
    native.check(
        catalog.digest(fit.RECEIPT) == FIT_RECEIPT, "Wrong original training partition"
    )
    train = fit.checked("fit.jsonl.gz")
    native.check(catalog.digest(train) == FIT_SHA, "Wrong reader FIT")
    catalog_ids, active_ids, pictured_ids, indexed = (
        set(),
        set(),
        set(),
        defaultdict(set),
    )
    for r in records():
        ident = r["lemma_id"]
        catalog_ids.add(ident)
        if (r["state"], r["revision_state"]) == ("active", "published"):
            active_ids.add(ident)
        if r["keys"] is not None:
            pictured_ids.add(ident)
            indexed[r["keys"]].add(ident)
    counts = Counter()
    unique = defaultdict(lambda: defaultdict(set))
    for line in native.records(train):
        counts["lines"] += 1
        for word, label in zip(line["words"], line["labels"], strict=True):
            keys = tuple(line["source"][word["word"]])
            ident = label["lemma_id"]
            native.check(
                word["id"] == label["id"]
                and native.H(native.dump(keys)) == word["form_sha256"],
                "FIT address mismatch",
            )
            hit = indexed.get(keys, set())
            flags = {
                "all": True,
                "id_in_archive": ident in catalog_ids,
                "id_active_published": ident in active_ids,
                "id_has_strict_spelling": ident in pictured_ids,
                "form_has_any_id": bool(hit),
                "form_has_attached_id": ident in hit,
                "form_has_only_attached_id": hit == {ident},
                "form_has_attached_id_plus_others": ident in hit and len(hit) > 1,
                "form_has_other_ids_only": bool(hit) and ident not in hit,
            }
            for metric, flag in flags.items():
                if flag:
                    counts[metric] += 1
                    u = unique[metric]
                    u["lemmas"].add(ident)
                    u["forms"].add(keys)
                    u["form_id_pairs"].add((keys, ident))
    native.check(counts["all"] == 64522 and counts["lines"] == 12549, "FIT cardinality")
    result = {
        "preparation_sha256": sha,
        "fit_sha256": FIT_SHA,
        "fit_preparation_sha256": FIT_RECEIPT,
        "lines": counts.pop("lines"),
        "coverage": {
            k: {"positions": n, **{t: len(v) for t, v in unique[k].items()}}
            for k, n in counts.items()
        },
    }
    write(OUT / "fit_coverage.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "compare"))
    p.add_argument("--preparation-sha256")
    args = p.parse_args()
    if args.mode == "prepare":
        r = build()
        print(catalog.digest(RECEIPT), r["status"], r["order"], r["strict_ink_forms"])
    else:
        print(json.dumps(compare(args.preparation_sha256)))
