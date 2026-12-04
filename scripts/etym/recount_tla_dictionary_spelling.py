"""Independently traverse publisher addresses and read back the 2018 dictionary images."""

from collections import Counter, defaultdict
from io import TextIOWrapper
import json
import re
import unicodedata
from zipfile import ZipFile

from scripts.etym import tla_dictionary_spelling as data
from scripts.etym import tla_translation_data as native
from scripts.etym.prepare_tla_translation import write


def lookup_table():
    signs = {}
    for cp in range(0x13000, 0x13430):
        c = chr(cp)
        m = re.fullmatch(
            r"EGYPTIAN HIEROGLYPH ([A-Z]+)([0-9]+)([A-Z]?)", unicodedata.name(c, "")
        )
        if m:
            category, number, suffix = m.groups()
            key = (category, int(number), suffix)
            native.check(key not in signs, "Nonunique Gardiner name")
            signs[key] = c
    return signs


def decode(word, lookup):
    graphs = word.get("graphics") or []
    if not graphs or not word.get("eClass", "").endswith("//BTSWord"):
        return None
    decoded, order = [], []
    for g in graphs:
        if not g.get("eClass", "").endswith("//BTSGraphic") or g.get("ignored"):
            return None
        code = g.get("code", "")
        m = re.fullmatch(r"-?([a-zA-Z]+)([0-9]{1,3})([a-zA-Z]?)", code)
        if m:
            group, number, suffix = m.groups()
            c = lookup.get((group.upper(), int(number), suffix.upper()))
        else:
            c = code if code in lookup.values() else None
        if not c:
            return None
        decoded.append(c)
        if "innerSentenceOrder" in g:
            order.append(g["innerSentenceOrder"])
    if order and (
        len(order) != len(decoded)
        or any(not isinstance(x, int) or isinstance(x, bool) for x in order)
        or any(b <= a for a, b in zip(order, order[1:]))
    ):
        return None
    try:
        return native.encode("".join(decoded), "source")[0]
    except ValueError:
        return None


def recount():
    receipt = json.loads(data.RECEIPT.read_bytes())
    overlap = data.OUT / "fit_coverage.json"
    fit_seal = json.loads(overlap.read_bytes())
    native.check(
        fit_seal["preparation_sha256"] == data.catalog.digest(data.RECEIPT)
        and receipt["archive_sha256"] == data.catalog.digest(data.ARCHIVE),
        "Source binding",
    )
    bank, lookup = data.palette(), lookup_table()
    by_keys, all_ids, active, strict = defaultdict(set), set(), set(), set()
    forms = {}
    partial = Counter()
    samples = {}
    ordered = []
    with ZipFile(data.ARCHIVE) as z, z.open(data.MEMBER) as raw, TextIOWrapper(
        raw
    ) as stream:
        for i, (r, out) in enumerate(
            zip(data.catalog.documents(stream), data.records(), strict=True)
        ):
            ident = r["_id"]
            native.check(
                (out["row"], out["lemma_id"], out["owner"], out["revision"])
                == (i, ident, r.get("owner"), r.get("_rev")),
                "Publisher address/credit mismatch",
            )
            all_ids.add(ident)
            pub = r["state"] == "active" and r["revisionState"] == "published"
            if pub:
                active.add(ident)
            ws = r.get("words", [])
            if len(ws) > 1:
                decoded = [decode(w, lookup) for w in ws]
                stratum = "published" if pub else "other"
                typ = (
                    "all_words"
                    if all(decoded)
                    else "some_words"
                    if any(decoded)
                    else "no_words"
                )
                partial[f"{stratum}/{typ}"] += 1
                samples.setdefault(
                    "multiple_word_objects",
                    dict(
                        row=i,
                        lemma_id=ident,
                        name=r.get("name"),
                        subentries=[
                            {
                                "wChar": w.get("wChar"),
                                "codes": [g.get("code") for g in w.get("graphics", [])],
                            }
                            for w in ws
                        ],
                    ),
                )
            expected = decode(ws[0], lookup) if len(ws) == 1 and pub else None
            native.check(
                out["keys"] == expected, "Source eligibility or native word mismatch"
            )
            if expected is None:
                continue
            strict.add(ident)
            by_keys[expected].add(ident)
            if expected not in forms:
                png = native.pack((expected,), bank)
                native.check(native.read(png) == (expected,), "PNG readback")
                forms[expected] = native.H(png)
            ordered.append((i, ident, forms[expected]))
            if len(by_keys[expected]) > 1:
                samples.setdefault(
                    "ambiguous_native_form",
                    {
                        "second_row": i,
                        "ids_at_first_repeat": sorted(by_keys[expected]),
                        "unicode": out["unicode"],
                        "native_png_sha256": forms[expected],
                    },
                )
    fit = data.fit.checked("fit.jsonl.gz")
    native.check(data.catalog.digest(fit) == fit_seal["fit_sha256"], "FIT binding")
    counts = Counter()
    for line in native.records(fit):
        for s, a in zip(line["words"], line["labels"], strict=True):
            lid = a["lemma_id"]
            pool = by_keys.get(tuple(line["source"][s["word"]]), set())
            counts["all"] += 1
            counts["id_in_archive"] += lid in all_ids
            counts["id_active_published"] += lid in active
            counts["id_has_strict_spelling"] += lid in strict
            counts["form_has_any_id"] += bool(pool)
            counts["form_has_attached_id"] += lid in pool
            counts["form_has_only_attached_id"] += pool == {lid}
            counts["form_has_attached_id_plus_others"] += lid in pool and len(pool) > 1
            counts["form_has_other_ids_only"] += bool(pool) and lid not in pool
    native.check(
        dict(counts) == {k: v["positions"] for k, v in fit_seal["coverage"].items()},
        "FIT reverse recount",
    )
    result = {
        "preparation_sha256": data.catalog.digest(data.RECEIPT),
        "fit_coverage_sha256": data.catalog.digest(overlap),
        "recount_code_sha256": data.catalog.digest(__file__),
        "raw_records_verified": len(all_ids),
        "eligible_rows": len(ordered),
        "distinct_pngs_verified": len(forms),
        "native_ink_tiles_used": len({k for f in forms for k in f}),
        "ordered_row_id_png_sha256": native.H(native.dump(ordered)),
        "fit_recount": counts,
        "multiple_word_objects_renderability": partial,
        "examples": samples,
    }
    write(data.OUT / "pixel_replay.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(recount(), ensure_ascii=False))
