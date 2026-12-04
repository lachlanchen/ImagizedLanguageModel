"""Verify the native TLA corpus rows against the addressed 2018 publisher records."""

from collections import Counter, defaultdict
from io import TextIOWrapper
import json
import unicodedata
from zipfile import ZipFile

from scripts.etym import tla_document_source as data
from scripts.etym import tla_translation_data as native


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def recount_overlaps():
    """Reverse the join: look up every later edition row among the admitted surfaces."""
    wanted = defaultdict(dict)
    for row in data.rows():
        sides = [("source", row.source_text, row.source, row.source_premium)]
        sides.extend(
            ("target", t["text"], t["target"], t["premium"])
            for t in row.translations
            if t["lang"] == "de"
        )
        for side, text, surface, recorded in sides:
            for mode, key in (("normalized", normalized(text)), ("native", surface)):
                if key is None:
                    continue
                old = wanted[side, mode].setdefault(key, recorded[mode])
                native.check(
                    old == recorded[mode], "Repeated surface has inconsistent addresses"
                )

    found = defaultdict(lambda: defaultdict(list))
    compared = Counter()
    for corpus, checksum in data.PREMIUM_SHA.items():
        path = data.PREMIUM / f"tla_{corpus}.jsonl"
        native.check(data.digest(path) == checksum, "Premium source " + corpus)
        with path.open() as f:
            for i, line in enumerate(f):
                original = json.loads(line)
                compared["rows"] += 1
                for side, field in (
                    ("source", "hieroglyphs"),
                    ("target", "translation"),
                ):
                    keys = {"normalized": normalized(original[field])}
                    try:
                        keys["native"] = native.encode(original[field], side)
                    except ValueError:
                        pass
                    for mode, key in keys.items():
                        compared[f"{side}/{mode}"] += 1
                        if key in wanted[side, mode]:
                            found[side, mode][key].append(f"tla:{corpus}:{i}")
    for typ, entries in wanted.items():
        for key, expected in entries.items():
            native.check(
                found[typ].get(key, []) == expected, "Premium overlap address mismatch"
            )
    return compared


def verify():
    receipt = json.loads(data.RECEIPT.read_bytes())
    for path, wanted in receipt["bindings"].items():
        native.check(data.digest(data.ROOT / path) == wanted, path)
    native.check(data.digest(data.ARCHIVE) == data.ARCHIVE_SHA, "2018 source")
    for name in receipt["files"]:
        data.checked_file(name)
    bank = data.palette()
    native.check(len(bank) == receipt["tiles"], "Palette cardinality")
    addressed = defaultdict(dict)
    for row in data.rows():
        member, di, si = row.address
        native.check(
            member == row.member and (di, si) not in addressed[member],
            "Duplicate address",
        )
        addressed[member][di, si] = row

    schema_path = data.ROOT / "references/evidence/tla_document_schema/recount.json"
    schema = json.loads(schema_path.read_bytes())
    native.check(
        schema["archive_sha256"] == data.ARCHIVE_SHA, "Independent census deposit"
    )
    for lang in ("de", "en"):
        ids = [
            r.sentence_id
            for group in addressed.values()
            for r in group.values()
            if any(t["lang"] == lang for t in r.translations)
        ]
        expected = schema["strict_by_language"][f"{lang}/direct"][
            "ordered_sentence_id_sha256"
        ]
        native.check(
            native.H(native.dump(ids)) == expected, "Independent ordered ID recount"
        )
    total = Counter()
    used_tiles = set()
    combined = []
    with ZipFile(data.ARCHIVE) as z:
        native.check(set(z.namelist()) == set(receipt["members"]), "ZIP roster")
        for name in z.namelist():
            want = addressed[name].copy()
            with z.open(name) as f:
                native.check(
                    data.stream_digest(f) == receipt["members"][name]["sha256"],
                    "Member " + name,
                )
            if not want:
                continue
            docs = {di for di, _ in want}
            with z.open(name) as f, TextIOWrapper(f, encoding="utf-8") as stream:
                for di, doc in enumerate(data.documents(stream)):
                    if di not in docs:
                        continue
                    native.check(
                        doc["state"] == "active"
                        and doc["revisionState"] == "published",
                        "Text status",
                    )
                    for si, s in enumerate(doc["textContent"]["textItems"]):
                        row = want.pop((di, si), None)
                        if row is None:
                            continue
                        native.check(
                            doc["_id"] == row.text_id
                            and s["_id"] == row.sentence_id
                            and s["state"] == "active"
                            and doc.get("owner") == row.credit
                            and tuple(data.parents(doc)) == row.parent_ids,
                            "Source identity",
                        )
                        items = s["sentenceItems"]
                        words, previous = [], None
                        for item in items:
                            native.check(
                                data.kind(item) == "BTSWord", "Unexpected sentence item"
                            )
                            letters = []
                            for g in item["graphics"]:
                                v = g["innerSentenceOrder"]
                                native.check(
                                    data.kind(g) == "BTSGraphic"
                                    and not g.get("ignored")
                                    and isinstance(v, int)
                                    and not isinstance(v, bool)
                                    and (previous is None or previous < v),
                                    "Graphic order",
                                )
                                letters.append(data.sign(g["code"]))
                                previous = v
                            words.append("".join(letters))
                        native.check(
                            " ".join(words) == row.source_text
                            and data.provenance_words(items) == list(row.words),
                            "Source spelling",
                        )
                        native.check(
                            native.encode(row.source_text, "source") == row.source,
                            "Source raster keys",
                        )
                        src_png = data.pack(row.source, bank)
                        native.check(
                            data.read(src_png) == row.source, "Source PNG round trip"
                        )
                        used_tiles.update(cell for word in row.source for cell in word)
                        total["source_pngs"] += 1
                        targets = []
                        raw = data.translation_fields(s)
                        native.check(len(raw) == len(row.translations), "Target count")
                        for (i, t), linked in zip(raw, row.translations, strict=True):
                            native.check(
                                (i, t.get("_id"), t["lang"], t["value"])
                                == (
                                    linked["index"],
                                    linked["id"],
                                    linked["lang"],
                                    linked["text"],
                                ),
                                "Target identity",
                            )
                            try:
                                keys = native.encode(t["value"], "target")
                            except ValueError as e:
                                native.check(
                                    linked["target"] is None
                                    and linked["failure"] == str(e),
                                    "Target failure",
                                )
                                continue
                            native.check(keys == linked["target"], "Target raster keys")
                            png = data.pack(keys, bank)
                            native.check(
                                data.read(png) == keys, "Target PNG round trip"
                            )
                            used_tiles.update(cell for word in keys for cell in word)
                            total[t["lang"] + "_target_pngs"] += 1
                            targets.append(native.H(png))
                        combined.append((row.id, native.H(src_png), targets))
            native.check(not want, "Unresolved addresses in " + name)
    native.check(
        total["source_pngs"] == receipt["released"]["any"]["rows"]
        and used_tiles == set(bank),
        "Incomplete replay or unused tile",
    )
    result = {
        "preparation_sha256": data.digest(data.RECEIPT),
        "replay_code_sha256": data.digest(__file__),
        "counts": total,
        "ordered_row_id_and_source_target_png_hashes_sha256": native.H(
            native.dump(combined)
        ),
        "verified_tiles": len(used_tiles),
        "reverse_premium_join": recount_overlaps(),
        "independent_schema_receipt_sha256": data.digest(schema_path),
    }
    data.write_json(data.PUBLIC / "pixel_replay.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(verify()))
