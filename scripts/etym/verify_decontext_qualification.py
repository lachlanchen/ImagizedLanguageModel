"""Check the registered training audit and output the reproducible qualification receipt."""

import gzip
import json
import os
from collections import Counter
from itertools import combinations
from pathlib import Path

from scripts.etym import prepare_decontext as data


def check_ballot(roster, decisions):
    groups = Counter()
    grades = Counter()
    for item, decision in zip(roster, decisions, strict=True):
        data.require(
            all(decision[k] == v for k, v in item.items()), "Wrong audited vote"
        )
        data.require(item["id"].startswith("decontext/train/"), "Non-training case")
        data.require(bool(decision["note"].strip()), "Missing rationale")
        category = item["category"]
        groups[category] += 1
        if category == "DONE":
            for key in ("resolved", "supported"):
                data.require(type(decision[key]) is bool, "Invalid grade")
                grades[key] += decision[key]
            grades["both"] += decision["resolved"] and decision["supported"]
        elif category == "UNNECESSARY":
            data.require(type(decision["stands_alone"]) is bool, "Invalid grade")
            grades["stands_alone"] += decision["stands_alone"]
    data.require(
        groups == {"DONE": 24, "UNNECESSARY": 8, "IMPOSSIBLE": 8}, "Audit sizes"
    )
    return dict(groups), dict(grades)


def verify():
    public = data.PUBLIC
    prep = data.read(public / "preparation.json")
    data.require(data.sha(data.PROTOCOL) == prep["registration_sha256"], "Registration")
    data.require(data.sha(Path(data.__file__)) == prep["builder_sha256"], "Builder")
    for name, expected in prep["files_sha256"].items():
        directory = (
            data.WORK
            if name.endswith((".sources.jsonl.gz", ".references.jsonl.gz"))
            else public
        )
        data.require(
            data.sha(directory / name) == expected, "Sealed file changed: " + name
        )
    for name, item in prep["raw_objects"].items():
        data.require(
            data.sha(data.RAW / name) == item["sha256"], "Raw object changed: " + name
        )

    checked = {}
    identities = {}
    for split in data.SPLITS:
        rows = votes = 0
        modes = Counter()
        for row, _, _ in data.checked_rows(split):
            rows += 1
            votes += len(row["annotations"])
            span, mode = data.source_span(
                row["paragraph_text"],
                row["original_sentence"],
                row["sentence_start_byte_offset"],
                row["sentence_end_byte_offset"],
            )
            data.require(
                span
                and row["paragraph_text"][slice(*span)] == row["original_sentence"],
                "Unverified sentence span",
            )
            modes[mode] += 1
        data.require(
            rows == prep["official"][split]["rows"]
            and modes == prep["official"][split]["offset_modes"],
            "Official rows or offset classification changed",
        )
        checked[split] = dict(
            rows=rows, ordered_votes=votes, exact_spans=sum(modes.values())
        )
        with gzip.open(public / f"{split}.manifest.jsonl.gz") as f:
            manifest = list(map(json.loads, f))
        identities[split] = {
            k: {r[k] for r in manifest}
            for k in (
                "component",
                "article_sha256",
                "sentence_sha256",
                "paragraph_sha256",
            )
        }
    for left, right in combinations(data.SPLITS, 2):
        for key in identities[left]:
            data.require(
                identities[left][key].isdisjoint(identities[right][key]),
                "Cross-split identity",
            )

    ranked = {"DONE": [], "UNNECESSARY": [], "IMPOSSIBLE": []}
    for r in data.samples("train"):
        seen = set()
        for index, a in enumerate(r["annotations"]):
            category = a["category"]
            if category == "DONE" and a["decontextualized_sentence"] == r["sentence"]:
                continue
            if category not in seen:
                seen.add(category)
                ranked[category].append(
                    (data.h("decontext-training-read-1|" + r["id"]), r["id"], index)
                )
    roster = [
        dict(id=sid, category=cat, annotation_index=index)
        for cat, n in (("DONE", 24), ("UNNECESSARY", 8), ("IMPOSSIBLE", 8))
        for _, sid, index in sorted(ranked[cat])[:n]
    ]
    data.require(
        roster == data.read(public / "audit_roster.json"),
        "Fixed audit membership or order",
    )
    with (public / "training_audit.jsonl").open() as f:
        sizes, grades = check_ballot(roster, map(json.loads, f))
    counts = {split: v["counts"] for split, v in prep["admitted"].items()}
    gates = {
        "changed_train": [counts["train"]["changed_available"], 1000],
        "identity_train": [counts["train"]["identity_available"], 256],
        "labeled_dev": [counts["dev"]["inputs"], 100],
        "labeled_held": [counts["held"]["inputs"], 100],
        "grounded_resolved_changes": [grades["both"], 20],
        "standalone_controls": [grades["stands_alone"], 6],
    }
    return dict(
        bindings={
            name: data.sha(public / name)
            for name in (
                "preparation.json",
                "audit_roster.json",
                "training_audit.jsonl",
            )
        },
        mirror_and_spans=checked,
        across_split_identity_collisions=0,
        audit_sizes=sizes,
        audit_grades=grades,
        gates={
            k: dict(observed=value, minimum=minimum, passed=value >= minimum)
            for k, (value, minimum) in gates.items()
        },
        qualified=all(value >= minimum for value, minimum in gates.values()),
    )


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    print(json.dumps(verify(), sort_keys=True, indent=2))
