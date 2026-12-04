"""Partition the strictly rendered German sentence records by carrier and surface."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from scripts.etym import tla_document_source as documents
from scripts.etym import tla_translation_data as native
from scripts import index_tla_document_hierarchy as hierarchy

ROOT = native.ROOT
OUT = ROOT / "references/evidence/tla_document_partition"
PROTOCOL = ROOT / "references/tla_document_partition_protocol.md"


def carriers(nodes, ident):
    stack = [(ident, frozenset())]
    resolved, incomplete = set(), set()
    while stack:
        key, path = stack.pop()
        if key in path:
            incomplete.add("cycle")
        elif key not in nodes:
            incomplete.add("missing_record")
        else:
            node = nodes[key]
            if (node["class"], node["type"]) == ("BTSTCObject", "TCObject"):
                resolved.add(key)
            elif not node["parents"]:
                incomplete.add("root_before_carrier")
            else:
                stack.extend((p, path | {key}) for p in node["parents"])
    return tuple(sorted(resolved)), tuple(sorted(incomplete))


def signature(value):
    return native.H(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    )


def collect(records, nodes):
    lookup = lru_cache(maxsize=None)(lambda key: carriers(nodes, key))
    rows = {}
    for row in records:
        german = [t for t in row.translations if t["lang"] == "de"]
        if not any(t["target"] is not None for t in german):
            continue
        resolved, problems = lookup(row.text_id)
        if row.id in rows:
            raise ValueError("Repeated publisher sentence ID")
        rows[row.id] = dict(
            id=row.id,
            sentence_id=row.sentence_id,
            address=row.address,
            text=row.text_id,
            member=row.member,
            carriers=resolved,
            ancestry_problems=problems,
            source=signature(row.source),
            targets=sorted(
                {
                    signature(" ".join(normalize("NFC", t["text"]).split()))
                    for t in german
                }
            ),
            native_targets=sorted(
                {signature(t["target"]) for t in german if t["target"] is not None}
            ),
            alternatives=len(german),
            premium_source=any(row.source_premium.values()),
            premium_german=any(any(t["premium"].values()) for t in german),
        )
    return rows


def components(rows):
    parent = {key: key for key in rows}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    seen = {}
    for key, r in rows.items():
        for kind, values in (
            ("text", [r["text"]]),
            ("carrier", r["carriers"]),
            ("source", [r["source"]]),
            ("target", r["targets"]),
        ):
            for value in values:
                other = seen.setdefault((kind, value), key)
                a, b = sorted((root(key), root(other)))
                parent[b] = a
    groups = defaultdict(list)
    for key in rows:
        groups[root(key)].append(key)
    return sorted(sorted(v) for v in groups.values())


def assignment(rows):
    groups = []
    for addresses in components(rows):
        rs = [rows[key] for key in addresses]
        carriers_ = sorted({c for r in rs for c in r["carriers"]})
        flags = dict(
            ancestry=any(len(r["carriers"]) != 1 or r["ancestry_problems"] for r in rs),
            premium_source=any(r["premium_source"] for r in rs),
            premium_german=any(r["premium_german"] for r in rs),
        )
        groups.append(
            dict(
                component=signature(["tla-carrier-partition-v1", addresses]),
                ids=addresses,
                carriers=carriers_,
                flags=flags,
                split="excluded",
            )
        )
    groups.sort(key=lambda g: (g["component"], g["ids"]))
    eligible = [g for g in groups if not any(g["flags"].values())]
    for i, g in enumerate(eligible):
        g["split"] = ("dev", "test", "train", "train")[i % 4]
    return groups


def census(rows, groups):
    splits, addresses = {}, {}
    for split in ("train", "dev", "test", "excluded"):
        cohort = [g for g in groups if g["split"] == split]
        rs = [rows[k] for g in cohort for k in g["ids"]]
        fields = dict(
            text={r["text"] for r in rs},
            carrier={c for r in rs for c in r["carriers"]},
            source={r["source"] for r in rs},
            target={t for r in rs for t in r["targets"]},
            native_target={t for r in rs for t in r["native_targets"]},
        )
        addresses[split] = fields
        splits[split] = dict(
            components=len(cohort),
            rows=len(rs),
            alternatives=sum(r["alternatives"] for r in rs),
            largest=max((len(g["ids"]) for g in cohort), default=0),
            member_rows=Counter(r["member"] for r in rs),
            **{k: len(s) for k, s in fields.items()},
        )
    intersections = {}
    for a, b in (("dev", "test"), ("train", "dev"), ("train", "test")):
        overlaps = {
            key: len(values & addresses[b][key]) for key, values in addresses[a].items()
        }
        if any(overlaps.values()):
            raise ValueError(f"Cross-split collision {a}/{b}: {overlaps}")
        intersections[a + "_" + b] = overlaps
    return dict(
        splits=splits,
        intersections=intersections,
        exclusions={
            flag: dict(
                components=sum(g["flags"][flag] for g in groups),
                rows=sum(len(g["ids"]) for g in groups if g["flags"][flag]),
            )
            for flag in ("ancestry", "premium_source", "premium_german")
        },
        replication_eligible=all(
            splits[s]["components"] >= 12 for s in ("dev", "test")
        ),
    )


def build(source_sha, hierarchy_sha):
    if (
        native.file_hash(documents.RECEIPT) != source_sha
        or native.file_hash(hierarchy.PUBLIC / hierarchy.RECEIPT) != hierarchy_sha
    ):
        raise ValueError("Source or hierarchy receipt changed")
    rows = collect(documents.rows(), hierarchy.load())
    groups = assignment(rows)
    assert groups == assignment(dict(reversed(rows.items())))
    result = census(rows, groups)
    payload = gzip.compress(b"".join(native.dump(g) + b"\n" for g in groups), mtime=0)
    result.update(
        source_sha256=source_sha,
        hierarchy_sha256=hierarchy_sha,
        script_sha256=native.file_hash(__file__),
        protocol_sha256=native.file_hash(PROTOCOL),
        groups_sha256=native.H(payload),
    )
    files = {"groups.jsonl.gz": payload, "result.json": native.dump(result) + b"\n"}
    if OUT.exists():
        if any((OUT / name).read_bytes() != b for name, b in files.items()):
            raise ValueError("Existing partition differs")
    else:
        with TemporaryDirectory(dir=OUT.parent) as work:
            stage = Path(work) / "partition"
            stage.mkdir()
            for name, b in files.items():
                (stage / name).write_bytes(b)
            stage.rename(OUT)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--hierarchy-sha256", required=True)
    opt = parser.parse_args()
    print(json.dumps(build(opt.source_sha256, opt.hierarchy_sha256), indent=2))
