"""Recount the 2018 archive's text hierarchy, direct sign paths and order evidence."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

ARCHIVE_SHA = "4dc4888588f9f8e08c95bad0209abc616e1ac11e131872446fc92b7f57e60821"
WORD = "BTSWord"
MARKER = "BTSMarker"


def tag(node):
    return node.get("eClass", "").rsplit("/", 1)[-1]


def signs():
    lookup = defaultdict(list)
    for cp in range(0x13000, 0x13430):
        name = unicodedata.name(chr(cp), "")
        m = re.fullmatch(r"EGYPTIAN HIEROGLYPH ([A-Z]+)([0-9]+)([A-Z]?)", name)
        if m:
            group, n, suffix = m.groups()
            lookup[group, int(n), suffix].append(cp)
    return lookup


def identify(code, lookup):
    if not isinstance(code, str):
        return None
    m = re.fullmatch(r"-?([A-Za-z]+)([0-9]+)([A-Za-z]?)", code, re.ASCII)
    if not m:
        return None
    group, n, suffix = m.groups()
    matches = lookup.get((group.upper(), int(n), suffix.upper()), ())
    return matches[0] if len(matches) == 1 else None


def word_path(word, lookup):
    graphics = word.get("graphics", [])
    if not graphics or any(tag(item) != "BTSGraphic" for item in graphics):
        return None
    cells = tuple(identify(item.get("code"), lookup) for item in graphics)
    if None in cells:
        return None
    return cells, [item.get("innerSentenceOrder") for item in graphics]


def order_status(orders):
    if not all(type(x) is int for x in orders):
        return "missing_or_noninteger"
    if any(a >= b for a, b in zip(orders, orders[1:])):
        return "duplicate_or_decreasing"
    return "increasing"


def count_sentence(s, lookup, counts, variants, shapes, addresses):
    items = s.get("sentenceItems", [])
    kinds = [tag(item) for item in items]
    languages = {
        v.get("lang")
        for v in s.get("translation", {}).get("translations", [])
        if str(v.get("value") or "").strip()
    }
    words, paths = [], []
    for item, kind in zip(items, kinds, strict=True):
        shapes["direct_item_class"][kind] += 1
        if kind == "BTSAmbivalence":
            scenarios = [case.get("scenario", []) for case in item.get("cases", [])]
            shapes["alternative_case_count"][str(len(scenarios))] += 1
            rendered = []
            lemma_streams = []
            for scenario in scenarios:
                shapes["alternative_scenario_length"][str(len(scenario))] += 1
                shapes["alternative_scenario_class"].update(
                    tag(token) for token in scenario
                )
                if scenario and all(tag(token) == WORD for token in scenario):
                    lemma_streams.append(
                        tuple(str(token.get("lKey")) for token in scenario)
                    )
                    paths_here = [word_path(token, lookup) for token in scenario]
                    if all(paths_here):
                        rendered.append(tuple(cells for cells, _ in paths_here))
            stats = shapes["alternative_comparison"]
            stats["all_paths_mappable"] += bool(scenarios) and len(rendered) == len(
                scenarios
            )
            stats["at_least_two_distinct_mappable_paths"] += len(set(rendered)) > 1
            stats["at_least_two_distinct_lemma_streams"] += len(set(lemma_streams)) > 1
        if kind != WORD:
            if kind != MARKER:
                shapes["other_item_child_fields"][
                    kind
                    + " "
                    + ",".join(k for k, v in item.items() if isinstance(v, list))
                ] += 1
            continue
        shapes["word_fields"].update(item.keys())
        shapes["word_state"][str(item.get("state", "absent"))] += 1
        graphics = item.get("graphics", [])
        for g in graphics:
            shapes["graphic_fields"].update(g.keys())
            shapes["graphic_class"][tag(g)] += 1
            if identify(g.get("code"), lookup) is None:
                shapes["unmapped_codes"][str(g.get("code"))] += 1
        path = word_path(item, lookup)
        if path and item.get("lKey"):
            lid = str(item["lKey"])
            variants[lid][path[0]] += 1
        paths.append(path)
        words.append(item)
    if not words or any(k not in (WORD, MARKER) for k in kinds) or not all(paths):
        return
    style = "markers" if MARKER in kinds else "direct"
    orders = [v for _, values in paths for v in values]
    order = order_status(orders)
    for lang in ("de", "en"):
        if lang not in languages:
            continue
        key = lang + "/" + style
        counts[key] += 1
        counts[key + "/" + order] += 1
        if any(g.get("ignored") for w in words for g in w["graphics"]):
            counts[key + "/contains_ignored_graphic"] += 1
        if order != "increasing" and all(
            order_status(values) == "increasing" for _, values in paths
        ):
            counts[key + "/wordwise_increasing_only"] += 1
        if order == "increasing":
            if orders[0] != 1 or any(b - a != 1 for a, b in zip(orders, orders[1:])):
                counts[key + "/increasing_noncanonical_numbering"] += 1
            addresses[lang, style].append(s.get("_id"))


def hierarchy(nodes, texts):
    metrics = Counter()
    child_texts = defaultdict(set)
    unresolved = Counter()
    parent_class = Counter()
    for ident in texts:
        node = nodes[ident]
        parents = node["parents"]
        metrics["texts"] += 1
        metrics["texts_without_direct_parent"] += not parents
        metrics["texts_multiple_distinct_parents"] += len(set(parents)) > 1
        metrics["texts_at_least_one_unresolved_parent"] += any(
            p not in nodes for p in parents
        )
        for p in set(parents):
            child_texts[p].add(ident)
            if p in nodes:
                target = nodes[p]
                parent_class[target["class"] + " / " + str(target["type"])] += 1
            else:
                unresolved[p] += 1
    # Some BTSText segments have another BTSText as parent. Count all ways
    # upward until the first BTSTCObject on each path; never pick just one.
    objects = defaultdict(set)
    cycles = unresolved_paths = with_multiple = 0
    for ident in texts:
        stack = [(ident, frozenset())]
        boundary = set()
        broken = loop = False
        while stack:
            k, anc = stack.pop()
            if k in anc:
                loop = True
                continue
            if k not in nodes:
                broken = True
                continue
            node = nodes[k]
            if node["class"] == "BTSTCObject":
                boundary.add(k)
                continue
            for p in node["parents"]:
                stack.append((p, anc | {k}))
        cycles += loop
        unresolved_paths += broken
        with_multiple += len(boundary) > 1
        for k in boundary:
            objects[k].add(ident)
    metrics.update(
        distinct_direct_parents=len(child_texts),
        unique_unresolved_direct_parents=len(unresolved),
        shared_direct_parents=sum(len(v) > 1 for v in child_texts.values()),
        texts_on_shared_direct_parents=len(
            set().union(*(s for s in child_texts.values() if len(s) > 1))
        ),
        nearest_object_ids=len(objects),
        nearest_objects_grouping_multiple_texts=sum(
            len(v) > 1 for v in objects.values()
        ),
        texts_with_resolved_object=len(set().union(*objects.values())),
        texts_with_multiple_nearest_objects=with_multiple,
        texts_with_cycle_before_object=cycles,
        texts_with_unresolved_path_before_object=unresolved_paths,
    )
    carriers = defaultdict(set)
    unresolved_carrier = multicarrier = 0
    for ident in texts:
        stack = [ident]
        visited = set()
        reached = set()
        while stack:
            k = stack.pop()
            if k in visited or k not in nodes:
                continue
            visited.add(k)
            node = nodes[k]
            if (node["class"], node["type"]) == ("BTSTCObject", "TCObject"):
                reached.add(k)
            else:
                stack.extend(node["parents"])
        unresolved_carrier += not reached
        multicarrier += len(reached) > 1
        for k in reached:
            carriers[k].add(ident)
    metrics.update(
        explicit_TCObject_ids=len(carriers),
        texts_without_explicit_TCObject=unresolved_carrier,
        texts_with_multiple_explicit_TCObjects=multicarrier,
        explicit_TCObjects_with_multiple_texts=sum(
            len(v) > 1 for v in carriers.values()
        ),
    )
    return dict(counts=metrics, parent_class_edges=parent_class)


def audit(archive):
    with archive.open("rb") as f:
        digest = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA:
        raise ValueError("Wrong corpus archive")
    lookup = signs()
    nodes = {}
    cumulative = Counter()
    sentences = Counter()
    duplicates = []
    textids = set()
    variants = defaultdict(Counter)
    shapes = defaultdict(Counter)
    addresses = defaultdict(list)
    members = {}
    refs = defaultdict(set)
    with ZipFile(archive) as z:
        for member in z.namelist():
            if not member.endswith(".json"):
                raise ValueError(member)
            payload = z.read(member)
            docs = json.loads(payload)
            info = dict(sha256=sha256(payload).hexdigest(), counts=Counter())
            del payload
            members[member] = info
            c = info["counts"]
            for record in docs:
                ident = record["_id"]
                parents = [
                    r["objectId"]
                    for r in record.get("relations", [])
                    if r.get("type") == "partOf" and r.get("objectId")
                ]
                node = dict(
                    member=member,
                    name=record.get("name"),
                    parents=parents,
                    type=record.get("type"),
                    **{"class": tag(record)},
                )
                if ident in nodes:
                    duplicates.append(
                        [ident, nodes[ident]["member"], member, nodes[ident] == node]
                    )
                nodes[ident] = node
                shapes["node_class"][tag(record)] += 1
                if tag(record) != "BTSText":
                    continue
                c["all_texts"] += 1
                if (record.get("revisionState"), record.get("state")) != (
                    "published",
                    "active",
                ):
                    continue
                c["published_active_texts"] += 1
                textids.add(ident)
                for s in record.get("textContent", {}).get("textItems", []):
                    shapes["text_item_class"][tag(s)] += 1
                    if tag(s) != "BTSSenctence" or s.get("state") != "active":
                        continue
                    c["active_sentences"] += 1
                    sentences[s.get("_id")] += 1
                    before = {k: len(v) for k, v in addresses.items()}
                    count_sentence(s, lookup, c, variants, shapes, addresses)
                    for key, ids in addresses.items():
                        if len(ids) > before.get(key, 0):
                            refs[key].add(ident)
            cumulative.update(c)
            del docs
    # Minimal original example demonstrating multiple text surfaces on one object.
    parent = "EKDRVTW2LBHMPHLS3END4FMYJE"
    sample = dict(
        object_id=parent,
        object=nodes[parent],
        text_children=[
            dict(id=k, name=nodes[k]["name"])
            for k in sorted(textids)
            if parent in nodes[k]["parents"]
        ],
    )
    hist = Counter(len(surfaces) for surfaces in variants.values())
    return dict(
        archive_sha256=ARCHIVE_SHA,
        unicode_version=unicodedata.unidata_version,
        members=members,
        counts=cumulative,
        duplicate_record_ids=duplicates,
        missing_active_sentence_ids=sentences[None],
        distinct_active_sentence_ids=len(set(sentences) - {None}),
        repeated_active_sentence_ids=sum(
            n > 1 for k, n in sentences.items() if k is not None
        ),
        hierarchy=hierarchy(nodes, textids),
        strict_by_language={
            f"{lang}/{style}": dict(
                sentences=len(ids),
                texts=len(refs[lang, style]),
                hierarchy=hierarchy(nodes, refs[lang, style]),
                ordered_sentence_id_sha256=sha256(
                    json.dumps(ids, separators=(",", ":")).encode()
                ).hexdigest(),
            )
            for (lang, style), ids in addresses.items()
        },
        word_spelling=dict(
            lemma_keys=len(variants),
            lemma_keys_multiple_native_forms=sum(v for k, v in hist.items() if k > 1),
            distinct_lemma_spelling_pairs=sum(k * v for k, v in hist.items()),
            max_forms=max(hist),
            direct_word_occurrences=sum(sum(v.values()) for v in variants.values()),
        ),
        schema={key: dict(counter.most_common(40)) for key, counter in shapes.items()},
        hierarchy_example=sample,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
