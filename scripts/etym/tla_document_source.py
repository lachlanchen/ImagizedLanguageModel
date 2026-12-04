"""Convert the 2018 TLA deposit to document-addressed native sentence pairs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from PIL import __version__ as PILLOW

from scripts.etym import tla_translation_data as native

ROOT = native.ROOT
PUBLIC = ROOT / "references/evidence/tla_document_source"
RECEIPT = PUBLIC / "preparation.json"
ARCHIVE = ROOT / "artifacts/tla_document_source/corpus.zip"
ARCHIVE_SHA = "4dc4888588f9f8e08c95bad0209abc616e1ac11e131872446fc92b7f57e60821"
PREMIUM = ROOT / "artifacts/tla_translation_data/upstream"
PREMIUM_SHA = {
    "earlier_egyptian": "13d4f6e17e5348c4a1dcf1c02795c8401367e187eaf903da325a1cf83a998f99",
    "late_egyptian": "dfded75c7d34bc1f2f12e18af6936394dc0c5cadacd1229dc28d46751d6389df",
}
FONT_SHA = {
    "source": "ad50e535500acc88b9582c648cc84ca9a4679c1810a426aa85b7ba8bada8af15",
    "target": "89c3c497f618fdaa0b2d1e98fef93582f28c71debd2c4a8cdf41f190ced2909d",
}
CREDIT = {
    "edition": "Thesaurus Linguae Aegyptiae, January 2018 database excerpt",
    "editors_berlin_brandenburg": ["Tonio Sebastian Richter", "Ingelore Hafemann"],
    "editors_saxony": ["Hans-Werner Fischer-Elfert", "Peter Dils"],
    "deposit": "https://edoc.bbaw.de/frontdoor/index/index/docId/2919",
    "license": "https://creativecommons.org/licenses/by-sa/4.0/",
}
pack, read = native.pack, native.read


def digest(path):
    with Path(path).open("rb") as f:
        return stream_digest(f)


def stream_digest(f):
    out = sha256()
    for block in iter(lambda: f.read(1 << 20), b""):
        out.update(block)
    return out.hexdigest()


def documents(stream, chunk=1 << 18):
    """Decode a JSON array one complete publisher object at a time."""
    decoder = json.JSONDecoder()
    buf = ""

    def whitespace():
        nonlocal buf
        buf = buf.lstrip()
        while not buf:
            s = stream.read(chunk)
            if not s:
                return
            buf = s.lstrip()

    def take(c):
        nonlocal buf
        whitespace()
        native.check(buf.startswith(c), f"Expected JSON {c}")
        buf = buf[1:]

    take("[")
    whitespace()
    if not buf.startswith("]"):
        while True:
            whitespace()
            native.check(buf.startswith("{"), "Expected a document record")
            size = chunk
            while True:
                try:
                    obj, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    more = stream.read(size)
                    if not more:
                        raise
                    buf += more
                    size = min(2 * size, 8 << 20)
            buf = buf[end:]
            yield obj
            whitespace()
            if buf.startswith("]"):
                break
            take(",")
    take("]")
    whitespace()
    native.check(not buf, "Trailing data after JSON array")


def kind(obj):
    return obj.get("eClass", "").rsplit("/", 1)[-1]


@lru_cache(maxsize=None)
def sign(code):
    if not isinstance(code, str):
        return None
    m = re.fullmatch(r"-?([A-Za-z]+)([0-9]{1,3})([A-Za-z]?)", code, flags=re.ASCII)
    if not m:
        return None
    cat, n, suffix = m.groups()
    try:
        char = unicodedata.lookup(
            f"EGYPTIAN HIEROGLYPH {cat.upper()}{int(n):03d}{suffix.upper()}"
        )
        if not 0x13000 <= ord(char) <= 0x1342F:
            return None
        native.chip("source", char)
        return char
    except (KeyError, ValueError):
        return None


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def path(sentence):
    words, orders, errors = [], [], set()
    items = sentence.get("sentenceItems", [])
    for item in items:
        tag = kind(item)
        if tag != "BTSWord":
            errors.add(
                {"BTSMarker": "marker", "BTSAmbivalence": "ambivalence"}.get(
                    tag, "other_item"
                )
            )
            continue
        cells = []
        graphics = item.get("graphics", [])
        if not graphics:
            errors.add("no_word_graphics")
        for graphic in graphics:
            if kind(graphic) != "BTSGraphic":
                errors.add("nondirect_graphic")
                continue
            if graphic.get("ignored"):
                errors.add("ignored_graphic")
            token = sign(graphic.get("code"))
            if token is None:
                errors.add("unknown_graphic")
            else:
                cells.append(token)
            orders.append(graphic.get("innerSentenceOrder"))
        words.append("".join(cells))
    if not words:
        errors.add("no_direct_words")
    if any(not integer(x) for x in orders):
        errors.add("missing_order")
    if any(integer(a) and integer(b) and a >= b for a, b in zip(orders, orders[1:])):
        errors.add("repeated_or_decreasing_order")
    return " ".join(words), orders, errors


def text_key(text):
    return native.H(" ".join(unicodedata.normalize("NFC", text).split()).encode())


def ink_key(seq):
    return native.H(native.dump(seq))


def premium_index():
    idx = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for corpus, expected in PREMIUM_SHA.items():
        p = PREMIUM / f"tla_{corpus}.jsonl"
        native.check(digest(p) == expected, "Premium checksum " + corpus)
        with p.open() as f:
            for i, raw in enumerate(f):
                row = json.loads(raw)
                ref = f"tla:{corpus}:{i}"
                counts["rows"] += 1
                for side, field in (
                    ("source", "hieroglyphs"),
                    ("target", "translation"),
                ):
                    t = row[field]
                    if not t.strip():
                        counts[side + "_empty"] += 1
                        continue
                    idx[side, "normalized"][text_key(t)].append(ref)
                    counts[side + "_normalized"] += 1
                    try:
                        seq = native.encode(t, side)
                    except ValueError as e:
                        counts[f"{side}_failure/{e}"] += 1
                    else:
                        idx[side, "native"][ink_key(seq)].append(ref)
                        counts[side + "_native"] += 1
    native.check(counts["rows"] == 16379, "Premium population")
    return idx, counts


def matches(idx, side, text, seq):
    return {
        "normalized": idx[side, "normalized"].get(text_key(text), []),
        "native": idx[side, "native"].get(ink_key(seq), []) if seq is not None else [],
    }


def translation_fields(sentence):
    return [
        (i, t)
        for i, t in enumerate(sentence.get("translation", {}).get("translations", []))
        if t.get("lang") in ("de", "en")
        and isinstance(t.get("value"), str)
        and t["value"].strip()
    ]


def parents(doc):
    return [
        r["objectId"]
        for r in doc.get("relations", [])
        if r.get("type") == "partOf" and r.get("objectId")
    ]


def lineage(text, nodes):
    def walk(carrier):
        queue, visited, hits, unresolved = [text], set(), set(), set()
        while queue:
            node = queue.pop()
            if node in visited:
                continue
            visited.add(node)
            if node not in nodes:
                unresolved.add(node)
                continue
            cls, tp, predecessors = nodes[node]
            if cls == "BTSTCObject" and (not carrier or tp == "TCObject"):
                hits.add(node)
            else:
                queue.extend(predecessors)
        return sorted(hits), sorted(unresolved)

    objects, _ = walk(False)
    carriers, unresolved = walk(True)
    return {
        "nearest_object_ids": objects,
        "carrier_ids": carriers,
        "unresolved_parent_ids": unresolved,
    }


def provenance_words(items):
    return [
        {
            "id": w["_id"],
            "codes": [g["code"] for g in w["graphics"]],
            "orders": [g["innerSentenceOrder"] for g in w["graphics"]],
        }
        for w in items
    ]


def census_sentence(doc, s, address, idx, bank, counts, samples):
    translations = translation_fields(s)
    langs = sorted({t["lang"] for _, t in translations})
    counts["active_sentences"] += 1
    counts["translation_set/" + ("+".join(langs) or "neither")] += 1
    source_text, orders, errors = path(s)
    for error in sorted(errors):
        counts["with/" + error] += 1
        samples.setdefault(
            "excluded/" + error,
            {"address": address, "sentence_id": s["_id"], "flags": sorted(errors)},
        )
    for lang in ["any"] + langs:
        domain = lang + "/"
        counts[domain + "sentences"] += 1
        unknown_order = {"missing_order", "repeated_or_decreasing_order"}
        if not (errors - unknown_order - {"marker"}):
            counts[
                domain + ("marked" if "marker" in errors else "direct") + "_mappable"
            ] += 1
        if errors == {"marker"}:
            counts[domain + "marked_increasing"] += 1
        if not errors:
            counts[domain + "strict_source"] += 1
    if errors or not translations:
        return None
    source = native.encode(source_text, "source", bank)
    source_matches = matches(idx, "source", source_text, source)
    targets = []
    for i, t in translations:
        target = failure = None
        try:
            target = native.encode(t["value"], "target", bank)
        except ValueError as e:
            failure = str(e)
        entry = {
            "index": i,
            "id": t.get("_id"),
            "lang": t["lang"],
            "text": t["value"],
            "target": target,
            "failure": failure,
            "record_credit": doc.get("owner"),
            "publisher_metadata": {
                k: v
                for k, v in t.items()
                if k not in ("value", "lang", "_id", "eClass")
            },
        }
        if t["lang"] == "de":
            overlap = matches(idx, "target", t["value"], target)
            entry["premium"] = overlap
            entry["same_premium_pair"] = {
                k: sorted(set(source_matches[k]).intersection(v))
                for k, v in overlap.items()
            }
        targets.append(entry)
        counts[f"{t['lang']}/strict_translation/" + (failure or "rendered")] += 1
    if not any(t["target"] is not None for t in targets):
        counts["no_renderable_translation"] += 1
        return None
    member = address[0]
    return {
        "id": f"tla2018:{doc['_id']}:{s['_id']}",
        "member": member,
        "address": address,
        "text_id": doc["_id"],
        "parent_ids": parents(doc),
        "sentence_id": s["_id"],
        "text_name": doc.get("name"),
        "revision": doc.get("_rev"),
        "corpus_prefix": doc.get("corpusPrefix"),
        "credit": doc.get("owner"),
        "source_text": source_text,
        "source": source,
        "source_premium": source_matches,
        "words": provenance_words(s["sentenceItems"]),
        "translations": targets,
    }


def write_gz(p, chunks):
    with gzip.GzipFile(str(p), "wb", mtime=0) as f:
        f.writelines(chunks)


def write_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def preparation():
    native.check(digest(ARCHIVE) == ARCHIVE_SHA, "2018 archive digest")
    for side, font in native.FONTS.items():
        native.check(digest(font) == FONT_SHA[side], "Font digest " + side)
    idx, premium_counts = premium_index()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    ledger, members, nodes, bank, samples = [], {}, {}, {}, {}
    counts, active_text_ids, sentence_ids = Counter(), set(), set()
    with ZipFile(ARCHIVE) as z:
        for name in z.namelist():
            stat = Counter()
            with z.open(name) as f:
                member_sha = stream_digest(f)
            with z.open(name) as raw, TextIOWrapper(raw, encoding="utf-8") as stream:
                for di, doc in enumerate(documents(stream)):
                    node = doc["_id"]
                    native.check(
                        node not in nodes, "Repeated publisher record ID " + node
                    )
                    nodes[node] = (kind(doc), doc.get("type"), parents(doc))
                    if kind(doc) != "BTSText":
                        continue
                    stat["texts"] += 1
                    if (
                        doc.get("state") != "active"
                        or doc.get("revisionState") != "published"
                    ):
                        continue
                    active_text_ids.add(node)
                    stat["active_published_texts"] += 1
                    text_languages = set()
                    for si, s in enumerate(
                        doc.get("textContent", {}).get("textItems", [])
                    ):
                        if kind(s) != "BTSSenctence" or s.get("state") != "active":
                            continue
                        native.check(
                            s["_id"] not in sentence_ids, "Repeated active sentence ID"
                        )
                        sentence_ids.add(s["_id"])
                        text_languages.update(
                            t["lang"] for _, t in translation_fields(s)
                        )
                        row = census_sentence(
                            doc, s, (name, di, si), idx, bank, stat, samples
                        )
                        if row:
                            ledger.append(row)
                            stat["released"] += 1
                    stat.update(lang + "/translated_texts" for lang in text_languages)
            members[name] = {
                "sha256": member_sha,
                "bytes": z.getinfo(name).file_size,
                "counts": stat,
            }
            counts.update(stat)
    for row in ledger:
        row["lineage"] = lineage(row["text_id"], nodes)
    coverage = {}
    for lang in ("de", "en", "any"):
        sub = [
            r
            for r in ledger
            if any(
                t["target"] and (lang == "any" or t["lang"] == lang)
                for t in r["translations"]
            )
        ]
        coverage[lang] = {
            "rows": len(sub),
            "distinct_source_ink": len({ink_key(r["source"]) for r in sub}),
            "texts": len({r["text_id"] for r in sub}),
            "carrier_ids": len({p for r in sub for p in r["lineage"]["carrier_ids"]}),
            "without_carrier": sum(not r["lineage"]["carrier_ids"] for r in sub),
            "multiple_carriers": sum(len(r["lineage"]["carrier_ids"]) > 1 for r in sub),
            "translations": sum(
                t["target"] is not None and (lang == "any" or t["lang"] == lang)
                for r in sub
                for t in r["translations"]
            ),
        }
    overlap_counts = {}
    for key in ("native", "normalized"):
        summary = Counter()
        for r in ledger:
            has_source = bool(r["source_premium"][key])
            de = [t for t in r["translations"] if t["lang"] == "de"]
            has_target = any(t["premium"][key] for t in de)
            summary["all_rows_source"] += has_source
            if de:
                summary["german_rows_source"] += has_source
                summary["german_rows_target"] += has_target
                summary["german_rows_either_side"] += has_source or has_target
                summary["german_rows_both_sides"] += has_source and has_target
                summary["german_rows_same_premium_row"] += any(
                    t["same_premium_pair"][key] for t in de
                )
        overlap_counts[key] = summary
    write_gz(PUBLIC / "rows.jsonl.gz", (native.dump(r) + b"\n" for r in ledger))
    used = {
        key
        for r in ledger
        for seq in [r["source"], *(t["target"] or () for t in r["translations"])]
        for word in seq
        for key in word
    }
    write_gz(PUBLIC / "tiles.bin.gz", (bank[k] for k in sorted(used)))
    write_json(
        PUBLIC / "examples.json",
        {
            "first_released_id": ledger[0]["id"] if ledger else None,
            "first_exclusions": samples,
        },
    )
    files = {
        f: digest(PUBLIC / f)
        for f in ("rows.jsonl.gz", "tiles.bin.gz", "examples.json")
    }
    bound = [
        "references/tla_document_source_protocol.md",
        "references/tla_document_source_conversion.md",
        "scripts/etym/tla_document_source.py",
        "scripts/etym/tla_translation_data.py",
    ]
    receipt = {
        "edition": CREDIT,
        "archive_sha256": ARCHIVE_SHA,
        "premium_inputs": PREMIUM_SHA,
        "font_sha256": FONT_SHA,
        "unicode_version": unicodedata.unidata_version,
        "pillow": PILLOW,
        "bindings": {f: digest(ROOT / f) for f in bound},
        "members": members,
        "counts": counts,
        "distinct_active_text_ids": len(active_text_ids),
        "distinct_active_sentence_ids": len(sentence_ids),
        "premium_counts": premium_counts,
        "premium_overlap": overlap_counts,
        "released": coverage,
        "tiles": len(used),
        "files": files,
    }
    write_json(RECEIPT, receipt)
    return receipt


@dataclass(frozen=True)
class DocumentSentence:
    id: str
    member: str
    address: tuple
    text_id: str
    parent_ids: tuple
    sentence_id: str
    text_name: str
    revision: str
    corpus_prefix: str
    credit: str
    source_text: str
    source: tuple
    source_premium: dict
    words: tuple
    lineage: dict
    translations: tuple


def checked_file(name):
    p = PUBLIC / name
    native.check(
        digest(p) == json.loads(RECEIPT.read_bytes())["files"][name], "Damaged " + name
    )
    return p


def rows():
    for row in native.records(checked_file("rows.jsonl.gz")):
        row["source"] = native.words(row["source"])
        for t in row["translations"]:
            if t["target"] is not None:
                t["target"] = native.words(t["target"])
        for key in ("address", "parent_ids", "words", "translations"):
            row[key] = tuple(row[key])
        yield DocumentSentence(**row)


def palette():
    bank = {}
    with gzip.open(checked_file("tiles.bin.gz"), "rb") as f:
        for tile in iter(lambda: f.read(1024), b""):
            native.check(len(tile) == 1024, "Truncated palette")
            bank[native.H(tile)] = tile
    return bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(preparation()["released"], ensure_ascii=False))
