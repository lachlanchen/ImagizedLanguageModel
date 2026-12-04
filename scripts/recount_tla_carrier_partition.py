"""Rebuild the registered 2018 TLA carrier partition from the two sealed ledgers."""

import gzip
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from scripts.etym import tla_translation_data as codec


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "references/evidence"
SOURCE = EVIDENCE / "tla_document_source"
HIERARCHY = EVIDENCE / "tla_document_schema"
PARENT = EVIDENCE / "tla_document_partition"
OUTPUT = EVIDENCE / "tla_carrier_recount/receipt.json"
SOURCE_SHA = "78eac4c6876c0adb2e2f98f8d098ce707915f778746b151e98cd14857b0feb30"
HIERARCHY_SHA = "c2d50c2ef40046e0bf18ae3bb27cd00371b4fbd797f9a11806b8cde9e9b6c3e2"
RESULT_SHA = "aeca4675bd61bfb853cdc791328637159678ae8f68b87a2cd1ce35f45dbe18fe"
PROTOCOL_SHA = "3cf53adf37b6edd74e0f465ba3f3c7b184de6e3c5fa2b5d56a3dfb7ef94eb7ca"
LABELS = ("dev", "test", "train", "train")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def authenticated(path, expected):
    check(digest(path) == expected, f"Digest mismatch in {path.name}")
    return json.loads(path.read_bytes())


def ledger(path, expected):
    check(digest(path) == expected, f"Digest mismatch in {path.name}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(map(json.loads, f))


def normalized(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def ancestry(nodes, text_id):
    """Follow each branch separately. A failed branch cannot be masked by a good one."""
    carriers, faults = set(), set()

    def visit(key, active):
        node = nodes.get(key)
        if node is None:
            faults.add("missing")
        elif key in active:
            faults.add("cycle")
        elif node["class"] == "BTSTCObject" and node["type"] == "TCObject":
            carriers.add(key)
        elif not node["parents"]:
            faults.add("root")
        else:
            for parent in node["parents"]:
                visit(parent, active | {key})

    visit(text_id, set())
    return frozenset(carriers), frozenset(faults)


@dataclass
class Line:
    id: str
    member: str
    text: str
    carriers: frozenset
    faults: frozenset
    source: tuple
    targets: frozenset
    native_targets: frozenset
    alternatives: int
    premium_source: bool
    premium_german: bool

    @property
    def ambiguous(self):
        return len(self.carriers) != 1 or bool(self.faults)


def lookup_keys(text, native):
    return {"normalized": normalized(text),
            "native": tuple(map(tuple, native)) if native is not None else None}


def premium_replay(records, premium_hashes):
    # Index just the 2018 keys sought. Compare literal normalized text and full
    # nested word/cell sequences, including repeated and edge whitespace slots.
    seen = {(side, test): {} for side in ("source", "target")
            for test in ("native", "normalized")}
    queries = []
    for row, german in records:
        sides = [("source", row["source_text"], row["source"], row["source_premium"])]
        sides.extend(("target", t["text"], t["target"], t["premium"]) for t in german)
        for side, text, surface, original in sides:
            keys = lookup_keys(text, surface)
            queries.append((row["id"], side, keys, original))
            for test, key in keys.items():
                if key is not None:
                    seen[side, test][key] = set()

    rows_checked = 0
    for corpus, expected in sorted(premium_hashes.items()):
        path = ROOT / f"artifacts/tla_translation_data/upstream/tla_{corpus}.jsonl"
        check(digest(path) == expected, f"Premium file {corpus}")
        with path.open(encoding="utf-8") as f:
            for index, line in enumerate(f):
                raw = json.loads(line)
                address = f"tla:{corpus}:{index}"
                rows_checked += 1
                for field, side in (("hieroglyphs", "source"), ("translation", "target")):
                    text = raw[field]
                    if not text.strip():
                        continue
                    try:
                        native = codec.encode(text, side)
                    except ValueError:
                        native = None
                    for test, key in lookup_keys(text, native).items():
                        hits = seen[side, test].get(key)
                        if hits is not None:
                            hits.add(address)

    overlaps = defaultdict(set)
    by_row = defaultdict(dict)
    for row_id, side, keys, original in queries:
        for test, key in keys.items():
            addresses = seen[side, test].get(key, set())
            check(sorted(addresses) == sorted(original[test]), f"Premium address {row_id}/{side}/{test}")
            if addresses:
                overlaps[row_id].add(side)
                by_row[row_id].setdefault(side, set()).add(test)
    counts = Counter(f"{side}_{test}" for matches in by_row.values()
                     for side, tests in matches.items() for test in tests)
    return overlaps, dict(premium_rows=rows_checked, checked_sides=len(queries),
                          direct_rows=len(by_row), direct_rows_by_test=counts)


def make_lines(records, nodes, overlaps):
    rows = []
    for row, german in records:
        text = row["text_id"]
        check(row["id"] == f"tla2018:{text}:{row['sentence_id']}", "Publisher ID")
        check(row["address"][0] == row["member"], "Publisher member")
        carriers, faults = ancestry(nodes, text)
        hits = overlaps.get(row["id"], set())
        rows.append(Line(row["id"], row["member"], text, carriers, faults,
                         tuple(map(tuple, row["source"])),
                         frozenset(normalized(t["text"]) for t in german),
                         frozenset(tuple(map(tuple, t["target"])) for t in german
                                   if t["target"] is not None),
                         len(german), "source" in hits, "target" in hits))
    check(len(rows) == len({r.id for r in rows}), "Repeated publisher ID")
    return rows


def component_key(ids):
    ordered = sorted(set(ids))
    data = json.dumps(["tla-carrier-partition-v1", ordered], ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def partition(rows):
    """Enumerate all unordered pairs, then walk the resulting undirected graph."""
    links = defaultdict(set)
    for a, b in combinations(rows, 2):
        if (a.text == b.text or a.source == b.source or
                a.carriers & b.carriers or a.targets & b.targets):
            links[a.id].add(b.id)
            links[b.id].add(a.id)
    index = {r.id: r for r in rows}
    remaining = set(index)
    groups = []
    while remaining:
        start = remaining.pop()
        members, frontier = {start}, [start]
        while frontier:
            fresh = remaining & links[frontier.pop()]
            frontier.extend(fresh)
            members.update(fresh)
            remaining.difference_update(fresh)
        rs = [index[k] for k in members]
        flags = dict(ancestry=any(r.ambiguous for r in rs),
                     premium_source=any(r.premium_source for r in rs),
                     premium_german=any(r.premium_german for r in rs))
        groups.append(dict(component=component_key(members), ids=sorted(members),
                           carriers=sorted(set().union(*(r.carriers for r in rs))),
                           flags=flags, split="excluded"))
    groups.sort(key=lambda g: (g["component"], g["ids"]))
    for rank, group in enumerate(g for g in groups if not any(g["flags"].values())):
        group["split"] = LABELS[rank % 4]
    return groups


def measures(rows, groups):
    index = {r.id: r for r in rows}
    splits, sets = {}, {}
    for split in ("dev", "test", "train", "excluded"):
        chosen = [g for g in groups if g["split"] == split]
        sample = [index[i] for g in chosen for i in g["ids"]]
        keys = dict(text={r.text for r in sample}, source={r.source for r in sample},
                    carrier={k for r in sample for k in r.carriers},
                    target={k for r in sample for k in r.targets},
                    native_target={k for r in sample for k in r.native_targets})
        sets[split] = keys
        splits[split] = dict(rows=len(sample), components=len(chosen),
                             alternatives=sum(r.alternatives for r in sample),
                             member_rows=Counter(r.member for r in sample),
                             largest=max((len(g["ids"]) for g in chosen), default=0),
                             **{k: len(v) for k, v in keys.items()})
    def totals(selected):
        return dict(rows=sum(len(g["ids"]) for g in selected), components=len(selected))
    exclusions = {flag: totals([g for g in groups if g["flags"][flag]])
                  for flag in ("ancestry", "premium_source", "premium_german")}
    combined = defaultdict(list)
    for group in groups:
        reason = "+".join(k for k, v in group["flags"].items() if v) or "eligible"
        combined[reason].append(group)
    intersections = {f"{a}_{b}": {k: len(v & sets[b][k]) for k, v in sets[a].items()}
                     for a, b in (("dev", "test"), ("train", "dev"), ("train", "test"))}
    return dict(splits=splits, intersections=intersections, exclusions=exclusions,
                replication_eligible=all(splits[s]["components"] >= 12 for s in ("dev", "test"))), {
                    k: totals(v) for k, v in combined.items()}


def recount():
    protocol = ROOT / "references/tla_document_partition_protocol.md"
    check(digest(protocol) == PROTOCOL_SHA, "Protocol changed")
    src = authenticated(SOURCE / "preparation.json", SOURCE_SHA)
    hier = authenticated(HIERARCHY / "hierarchy.json", HIERARCHY_SHA)
    check(src["archive_sha256"] == hier["archive_sha256"], "Different 2018 archives")
    check(digest(Path(codec.__file__)) == src["bindings"]["scripts/etym/tla_translation_data.py"],
          "Native rasterizer changed")
    for side, path in codec.FONTS.items():
        check(digest(path) == src["font_sha256"][side], "Font mismatch")
    source_rows = ledger(SOURCE / "rows.jsonl.gz", src["files"]["rows.jsonl.gz"])
    hierarchy = ledger(HIERARCHY / "hierarchy.jsonl.gz", hier["files"]["hierarchy.jsonl.gz"])
    nodes = {n["id"]: n for n in hierarchy}
    check(len(hierarchy) == len(nodes), "Duplicate hierarchy ID")

    records = []
    for r in source_rows:
        german = [t for t in r["translations"] if t["lang"] == "de"]
        if any(t["target"] is not None for t in german):
            records.append((r, german))
    overlaps, premium = premium_replay(records, src["premium_inputs"])
    rows = make_lines(records, nodes, overlaps)
    groups = partition(rows)
    check(groups == partition(rows[::-1]), "Input order dependence")
    result, joint = measures(rows, groups)

    published = authenticated(PARENT / "result.json", RESULT_SHA)
    check(published["source_sha256"] == SOURCE_SHA and published["hierarchy_sha256"] == HIERARCHY_SHA
          and published["protocol_sha256"] == PROTOCOL_SHA, "Partition inputs differ")
    official = ledger(PARENT / "groups.jsonl.gz", published["groups_sha256"])
    check(groups == official, "Component identity, membership, ordering, flags, carriers or split mismatch")
    for field, value in result.items():
        check(value == published[field], f"Partition aggregate {field} differs")
    biggest = max(groups, key=lambda g: len(g["ids"]))
    largest_ids = set(biggest["ids"])
    sample = [r for r in rows if r.id in largest_ids]
    return dict(source_sha256=SOURCE_SHA, hierarchy_sha256=HIERARCHY_SHA,
                protocol_sha256=PROTOCOL_SHA, primary_sha256=RESULT_SHA,
                verified_groups_sha256=published["groups_sha256"], script_sha256=digest(Path(__file__)),
                hierarchy_nodes=len(nodes), admitted_rows=len(rows), verified_components=len(groups),
                row_identity_and_membership_match=True, reversed_input_match=True, premium=premium,
                direct_ancestry_fault_rows=sum(r.ambiguous for r in rows),
                direct_fault_types=Counter(t for r in rows for t in r.faults),
                direct_rows_multiple_carriers=sum(len(r.carriers) > 1 for r in rows),
                rows_with_resolved_and_incomplete_paths=sum(bool(r.carriers and r.faults) for r in rows),
                largest_component=dict(component=biggest["component"], rows=len(sample),
                                       carriers=len(biggest["carriers"]), texts=len({r.text for r in sample}),
                                       member_rows=Counter(r.member for r in sample)),
                mutually_exclusive_component_flags=joint, **result)


if __name__ == "__main__":
    report = recount()
    encoded = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    OUTPUT.parent.mkdir(exist_ok=True)
    if OUTPUT.exists():
        check(OUTPUT.read_bytes() == encoded, "Existing recount differs")
    else:
        OUTPUT.write_bytes(encoded)
    print(f"{digest(OUTPUT)}  {OUTPUT.relative_to(ROOT)}")
