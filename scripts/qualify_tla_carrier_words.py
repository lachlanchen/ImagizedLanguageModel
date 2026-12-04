"""Qualify fully pictured 2018 Egyptian word readings without fitting or scoring a model."""

from collections import Counter, defaultdict
import gzip
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.etym import tla_carrier_word_data as data
from scripts.etym import tla_document_source as edition
from scripts.etym import tla_translation_data as native
from scripts.etym import tla_word_reading_data as fit
from scripts.recount_tla_carrier_partition import ancestry, normalized, HIERARCHY_SHA

PROTOCOL = data.ROOT / "references/tla_carrier_word_protocol.md"
HIER = data.ROOT / "references/evidence/tla_document_schema"
FIT_SHA = "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6"
SOURCE_SHA = "78eac4c6876c0adb2e2f98f8d098ce707915f778746b151e98cd14857b0feb30"
check = native.check


def packrows(rows):
    return gzip.compress(b"".join(native.dump(r) + b"\n" for r in rows), mtime=0)


def store(path, buf):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(path.read_bytes() == buf, "Existing qualification differs: " + path.name)
    else:
        path.write_bytes(buf)


def inventories():
    check(native.file_hash(fit.RECEIPT) == FIT_SHA, "FIT signature")
    forms, lemmas, pairs = set(), set(), set()
    counts = Counter()
    for row in fit.records(fit.checked("fit.jsonl.gz")):
        counts["lines"] += 1
        for span, label in zip(row["words"], row["labels"], strict=True):
            word = tuple(row["source"][span["word"]])
            lid = label["lemma_id"]
            counts["words"] += 1
            forms.add(word)
            lemmas.add(lid)
            pairs.add((word, lid))
    check(counts == {"lines": 12549, "words": 64522}, "FIT population")
    return forms, lemmas, pairs


def premium():
    text_keys, ink_keys = defaultdict(list), defaultdict(list)
    counts = Counter()
    for member, sha in edition.PREMIUM_SHA.items():
        p = edition.PREMIUM / f"tla_{member}.jsonl"
        check(edition.digest(p) == sha, "Changed premium source")
        with p.open(encoding="utf-8") as f:
            for i, raw in enumerate(f):
                text = json.loads(raw)["hieroglyphs"]
                rid = f"tla:{member}:{i}"
                counts["rows"] += 1
                text_keys[normalized(text)].append(rid)
                try:
                    seq = native.encode(text, "source")
                except ValueError:
                    counts["unrenderable"] += 1
                else:
                    ink_keys[native.H(native.dump(seq))].append(rid)
                    counts["renderable"] += 1
    check(counts["rows"] == 16379, "Wrong premium population")
    return text_keys, ink_keys, counts


def lemma_key(value):
    if isinstance(value, str) and value.strip():
        return value
    return str(value) if type(value) is int else None


def collect(nodes, premium_text, premium_ink):
    rows, labels, totals, members = [], {}, Counter(), {}
    lookup, palette = {}, {}
    with ZipFile(edition.ARCHIVE) as archive:
        for member in archive.namelist():
            c = Counter()
            with archive.open(member) as raw, TextIOWrapper(
                raw, encoding="utf-8"
            ) as stream:
                for di, doc in enumerate(edition.documents(stream)):
                    if (
                        edition.kind(doc),
                        doc.get("state"),
                        doc.get("revisionState"),
                    ) != ("BTSText", "active", "published"):
                        continue
                    text_id = doc["_id"]
                    c["active_published_texts"] += 1
                    for si, sent in enumerate(
                        doc.get("textContent", {}).get("textItems", [])
                    ):
                        if (edition.kind(sent), sent.get("state")) != (
                            "BTSSenctence",
                            "active",
                        ):
                            continue
                        c["active_sentences"] += 1
                        items = sent.get("sentenceItems", [])
                        strict = bool(items)
                        parts, previous_order = [], None
                        for item in items:
                            if edition.kind(item) != "BTSWord":
                                strict = False
                                continue
                            c["direct_words"] += 1
                            if item.get("state", "active") != "active":
                                strict = False
                                continue
                            text, orders, errors = edition.path(
                                {"sentenceItems": [item]}
                            )
                            if errors:
                                strict = False
                                continue
                            c["locally_strict_words"] += 1
                            lid = lemma_key(item.get("lKey"))
                            c["locally_strict_keyed_words"] += lid is not None
                            if (
                                previous_order is not None
                                and orders[0] <= previous_order
                            ):
                                strict = False
                            previous_order = orders[-1]
                            parts.append(text)
                        if not strict:
                            continue
                        text = " ".join(parts)
                        seq = native.encode(text, "source", palette)
                        hin = native.H(native.dump(seq))
                        image = native.pack(seq, palette)
                        check(native.read(image) == seq, "Native strip readback")
                        if text_id not in lookup:
                            lookup[text_id] = ancestry(nodes, text_id)
                        carriers, faults = lookup[text_id]
                        rid = f"tla2018:{text_id}:{sent['_id']}"
                        check(rid not in labels, "Duplicate publisher row")
                        words, targets, offset = [], [], 0
                        for slot, (keys, item) in enumerate(
                            zip(seq, items, strict=True)
                        ):
                            wid = rid + f"/word/{slot}"
                            end = offset + len(keys)
                            words.append(
                                dict(
                                    id=wid,
                                    publisher_word_id=item.get("_id"),
                                    position=slot,
                                    word=slot,
                                    start=offset,
                                    end=end,
                                    form_sha256=native.H(native.dump(keys)),
                                    codes=[v["code"] for v in item["graphics"]],
                                    orders=[
                                        v["innerSentenceOrder"]
                                        for v in item["graphics"]
                                    ],
                                )
                            )
                            targets.append(
                                dict(
                                    id=wid,
                                    lemma_key=item.get("lKey"),
                                    lemma_id=lemma_key(item.get("lKey")),
                                )
                            )
                            offset = end + 1
                        labels[rid] = targets
                        hits = dict(
                            normalized=premium_text.get(normalized(text), []),
                            native=premium_ink.get(hin, []),
                        )
                        rows.append(
                            dict(
                                id=rid,
                                member=member,
                                text_id=text_id,
                                sentence_id=sent["_id"],
                                address=[member, di, si],
                                credit=doc.get("owner"),
                                revision=doc.get("_rev"),
                                parent_ids=nodes[text_id]["parents"],
                                carriers=sorted(carriers),
                                faults=sorted(faults),
                                source_text=text,
                                source=seq,
                                source_sha256=hin,
                                png_sha256=native.H(image),
                                words=words,
                                premium_hits=hits,
                            )
                        )
                        c["complete_strict_lines"] += 1
                        c["complete_strict_words"] += len(words)
                        c["complete_strict_keyed_words"] += sum(
                            t["lemma_id"] is not None for t in targets
                        )
            totals.update(c)
            members[member] = dict(c)
    return rows, labels, totals, members


def classify(rows, labels):
    # Incidence lists connect lines only through carrier, text or exact complete ink.
    incidence = defaultdict(list)
    line_keys = {}
    for r in rows:
        k = r["id"]
        keys = [
            ("text", r["text_id"]),
            ("source", r["source_sha256"]),
            *(("carrier", c) for c in r["carriers"]),
        ]
        line_keys[k] = keys
        for key in keys:
            incidence[key].append(k)
    by_id = {r["id"]: r for r in rows}
    unseen = set(by_id)
    groups = []
    while unseen:
        member = unseen.pop()
        ids, stack, visited = [member], [member], set()
        while stack:
            for key in line_keys[stack.pop()]:
                if key not in visited:
                    visited.add(key)
                    new = unseen.intersection(incidence[key])
                    unseen.difference_update(new)
                    ids.extend(new)
                    stack.extend(new)
        ids.sort()
        rs = [by_id[i] for i in ids]
        bad = sorted(
            {
                flag
                for r in rs
                for flag, status in (
                    ("ancestry", len(r["carriers"]) != 1 or r["faults"]),
                    ("premium", any(r["premium_hits"].values())),
                )
                if status
            }
        )
        if not any(t["lemma_id"] is not None for i in ids for t in labels[i]):
            bad.append("no_key")
        digest = native.H(native.dump(["tla-carrier-word-v1", ids]))
        groups.append(dict(component=digest, ids=ids, exclusion=bad, split="excluded"))
    groups.sort(key=lambda g: (g["component"], g["ids"]))
    for i, g in enumerate(g for g in groups if not g["exclusion"]):
        g["split"] = data.SPLITS[i % 2]
    return groups


def describe(rs, labels, inventory):
    forms, lemmas, pairs = inventory
    surfaces = defaultdict(list)
    occurrences, distinct, key_ids = Counter(), Counter(), set()
    group_support, novel_ids, unseen_carriers = set(), set(), set()
    by_member = Counter(r["member"] for r in rs)

    def categories(word, lid):
        if lid is None:
            return ["unkeyed"]
        return [
            "keyed",
            "fit_form" if word in forms else "unseen_form",
            "fit_lemma" if lid in lemmas else "nonfit_lemma",
            ("fit" if word in forms else "unseen")
            + "_form_"
            + ("fit" if lid in lemmas else "nonfit")
            + "_lemma",
            "fit_pair" if (word, lid) in pairs else "nonfit_pair",
        ]

    for r in rs:
        for i, t in enumerate(labels[r["id"]]):
            lid = t["lemma_id"]
            word = r["source"][i]
            occurrences.update(categories(word, lid))
            surfaces[r["source_sha256"], i].append((r, word, lid))
            if lid is not None:
                key_ids.add(lid)
    for entries in surfaces.values():
        lids = {e[2] for e in entries}
        if None in lids or len(lids) != 1:
            distinct["missing_or_conflicting"] += 1
            distinct["contains_missing"] += None in lids
            distinct["multiple_recorded_ids"] += len(lids - {None}) > 1
            continue
        r, word, lid = entries[0]
        distinct.update(categories(word, lid))
        if lid not in lemmas:
            novel_ids.add(lid)
            group_support.add(r["component"])
            unseen_carriers.update(c for x, _, _ in entries for c in x["carriers"])
    return dict(
        lines=len(rs),
        source_images=len({r["png_sha256"] for r in rs}),
        components=len({r["component"] for r in rs}),
        carriers=len({c for r in rs for c in r["carriers"]}),
        texts=len({r["text_id"] for r in rs}),
        member_lines=by_member,
        words=sum(len(r["words"]) for r in rs),
        distinct_positions=len(surfaces),
        distinct_lemma_ids=len(key_ids),
        occurrences=occurrences,
        unique_positions=distinct,
        nonfit_consistent_distinct_ids=len(novel_ids),
        nonfit_components=len(group_support),
        nonfit_carriers=len(unseen_carriers),
    )


def prepare():
    check(
        edition.digest(edition.ARCHIVE) == edition.ARCHIVE_SHA, "2018 archive mismatch"
    )
    check(native.file_hash(edition.RECEIPT) == SOURCE_SHA, "2018 conversion receipt")
    source = json.loads(edition.RECEIPT.read_bytes())
    for path in (Path(edition.__file__), Path(native.__file__)):
        check(
            native.file_hash(path)
            == source["bindings"][str(path.relative_to(data.ROOT))],
            "Changed source codec",
        )
    for side, path in native.FONTS.items():
        check(native.file_hash(path) == source["font_sha256"][side], "Changed font")
    h = HIER / "hierarchy.json"
    check(native.file_hash(h) == HIERARCHY_SHA, "Hierarchy seal")
    hp = HIER / "hierarchy.jsonl.gz"
    check(
        native.file_hash(hp) == json.loads(h.read_bytes())["files"][hp.name],
        "Hierarchy rows",
    )
    nodes = {n["id"]: n for n in native.records(hp)}
    inventory = inventories()
    text_idx, ink_idx, pc = premium()
    rows, labels, totals, members = collect(nodes, text_idx, ink_idx)
    groups = classify(rows, labels)
    check(groups == classify(rows[::-1], labels), "Input-order dependence")
    index = {i: g for g in groups for i in g["ids"]}
    for r in rows:
        r.update(component=index[r["id"]]["component"], split=index[r["id"]]["split"])
    partitions = {
        s: [r for r in rows if r["split"] == s] for s in (*data.SPLITS, "excluded")
    }
    metrics = {s: describe(rs, labels, inventory) for s, rs in partitions.items()}
    overlap = {}
    for key in ("text_id", "carriers", "png_sha256", "source_sha256", "component"):
        a, b = [
            set(
                c
                for r in partitions[s]
                for c in (r[key] if key == "carriers" else [r[key]])
            )
            for s in data.SPLITS
        ]
        overlap[key] = len(a & b)
    check(not any(overlap.values()), "DEV/TEST leakage")
    shortfall = {
        s: dict(
            components=max(0, 12 - metrics[s]["components"]),
            nonfit_positions=max(
                0, 24 - metrics[s]["unique_positions"]["nonfit_lemma"]
            ),
            nonfit_components=max(0, 6 - metrics[s]["nonfit_components"]),
        )
        for s in data.SPLITS
    }
    rowclean = [
        r
        for r in rows
        if len(r["carriers"]) == 1
        and not r["faults"]
        and not any(r["premium_hits"].values())
    ]
    outputs = {"groups.jsonl.gz": packrows(groups)}
    private = {}
    for s, rs in partitions.items():
        outputs[s + ".sources.jsonl.gz"] = packrows(rs)
        if s in data.SPLITS:
            private[s + ".references.jsonl.gz"] = packrows(
                dict(id=r["id"], words=labels[r["id"]]) for r in rs
            )
    for name, buf in outputs.items():
        store(data.PUBLIC / name, buf)
    for name, buf in private.items():
        store(data.PRIVATE / name, buf)
    result = dict(
        protocol_sha256=native.file_hash(PROTOCOL),
        code_sha256=native.file_hash(__file__),
        api_sha256=native.file_hash(data.__file__),
        hierarchy_sha256=HIERARCHY_SHA,
        source_sha256=SOURCE_SHA,
        premium_inputs=edition.PREMIUM_SHA,
        archive_sha256=edition.ARCHIVE_SHA,
        fit_sha256=FIT_SHA,
        rights=edition.CREDIT,
        raw=totals,
        archive_members=members,
        premium=pc,
        fit=dict(
            forms=len(inventory[0]),
            lemma_ids=len(inventory[1]),
            pairs=len(inventory[2]),
        ),
        full=describe(rows, labels, inventory),
        individually_clean=describe(rowclean, labels, inventory),
        direct_premium_lines=sum(any(r["premium_hits"].values()) for r in rows),
        direct_bad_ancestry=sum(
            len(r["carriers"]) != 1 or bool(r["faults"]) for r in rows
        ),
        components=len(groups),
        splits=metrics,
        intersections=overlap,
        shortfalls=shortfall,
        eligible=not any(any(s.values()) for s in shortfall.values()),
        files={k: native.H(v) for k, v in outputs.items()},
        private_files={k: native.H(v) for k, v in private.items()},
    )
    store(data.RECEIPT, native.dump(result) + b"\n")
    print(
        native.file_hash(data.RECEIPT),
        json.dumps({"raw": totals, "shortfalls": shortfall}),
    )


if __name__ == "__main__":
    prepare()
