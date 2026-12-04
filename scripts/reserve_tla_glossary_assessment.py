"""Recount visible cue contrasts and independently select new TLA sources."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json

from scripts import assess_visual_usage as audit
from scripts.reserve_tla_translation import ROOT, SPLITS, checked, decode

EVIDENCE = ROOT / "references/evidence"
NATIVE = EVIDENCE / "tla_lexical_cue_release"
QWEN = EVIDENCE / "tla_glossary_translation"
PUB = EVIDENCE / "tla_glossary_assessment"
PROTOCOL = ROOT / "references/tla_glossary_assessment_protocol.md"
PROTOCOL_SHA = "8d7d27976cc10fc32c19b748c2d985b9817df70ce8cb4ad1e9579b8106bebc54"
ARMS = ("context", "focal", "exchanged", "none", "nearest")
require = audit.require


def compact(obj):
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def priority(*parts):
    return sha256(compact(parts)).digest(), parts[-1].encode()


def contrast_panel(split, rows):
    components = defaultdict(list)
    seen = set()
    for r in rows:
        require(r["id"] not in seen, "Duplicate Census ID")
        seen.add(r["id"])
        changed = compact(r["context"]) != compact(r["focal"])
        require(changed == r["changed"], "Incorrect contrast flag")
        if changed:
            components[r["component"]].append(r)
    order = sorted(components, key=lambda c: priority("tla-cue-component-v1", split, c))
    panel = []
    for c in order[:16]:
        panel.append(
            min(
                components[c],
                key=lambda r: priority("tla-cue-source-v1", split, c, r["id"]),
            )
        )
    counts = dict(
        sources=len(rows),
        components=len({r["component"] for r in rows}),
        changed_sources=sum(map(len, components.values())),
        changed_components=len(components),
    )
    return counts, panel


def reserve(census_sha, data_sha):
    from scripts.etym import tla_glossary_translation_data as data

    checked(PROTOCOL, PROTOCOL_SHA)
    census = json.loads(checked(NATIVE / "census.json", census_sha))
    checked(data.RECEIPT, data_sha)
    groups = {}
    cases = {}
    cue_pins = {}
    for sp in SPLITS:
        fname = sp + ".cues.jsonl.gz"
        cue_pins[fname] = census["files"][fname]
        rows = list(
            map(
                json.loads,
                gzip.decompress(checked(NATIVE / fname, cue_pins[fname])).splitlines(),
            )
        )
        by_id = {}
        for row, source in zip(rows, data.inputs(sp), strict=True):
            require(
                row["id"] == source.id
                and row["component"] == source.component
                and row["source"] == sha256(source.png).hexdigest()
                and decode(source.png) == source.source,
                "Input census disagrees with source bank",
            )
            n = sum(bool(word) for word in source.source)
            for cues in (row["context"], row["focal"]):
                positions = []
                for i, items in cues:
                    require(
                        type(i) is int
                        and 1 <= i <= n
                        and type(items) is list
                        and items
                        and all(isinstance(s, str) and s for s in items),
                        "Malformed visible cue",
                    )
                    positions.append(i)
                require(
                    positions == sorted(set(positions)), "Repeated or displaced cue"
                )
            by_id[row["id"]] = (source.corpus, source.row)
        groups[sp], chosen = contrast_panel(sp, rows)
        cases[sp] = []
        for i, row in enumerate(chosen):
            donor = chosen[(i + 1) % len(chosen)]
            cues = {k: row[k] for k in ("context", "focal")}
            cues.update(exchanged=donor["context"], none=[])
            corpus, original_row = by_id[row["id"]]
            cases[sp].append(
                dict(
                    id=row["id"],
                    component=row["component"],
                    split=sp,
                    source=row["source"],
                    donor_id=donor["id"],
                    cues=cues,
                    corpus=corpus,
                    row=original_row,
                )
            )
        groups[sp]["selected_empty_lists"] = {
            k: sum(not r["cues"][k] for r in cases[sp]) for k in ARMS[:-1]
        }
        groups[sp]["selected_identical_context_exchanged"] = sum(
            r["cues"]["context"] == r["cues"]["exchanged"] for r in cases[sp]
        )
    passed = all(g["changed_components"] >= 16 for g in groups.values())
    report = dict(
        protocol_sha256=PROTOCOL_SHA,
        census_sha256=census_sha,
        preparation_sha256=data_sha,
        cue_files=cue_pins,
        qualification=groups,
        qualified=passed,
        cases=cases if passed else {},
    )
    audit.save(PUB / "reservation.json", audit.encode(report))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--census-sha256", required=True)
    p.add_argument("--data-sha256", required=True)
    args = p.parse_args()
    print(json.dumps(reserve(args.census_sha256, args.data_sha256)["qualification"]))
