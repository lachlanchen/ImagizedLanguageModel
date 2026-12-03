"""Select, seal and restore individually reviewed training annotations."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path

from scripts.etym import prepare_decontext as data

PUBLIC = data.ROOT / "references/evidence/verified_decontext"
WORK = data.ROOT / "artifacts/verified_decontext"
PROTOCOL = data.ROOT / "references/verified_decontext_training_protocol.md"
PARTITIONS = "ABC"
FIELDS = (
    "id",
    "annotation_index",
    "category",
    "source_sha256",
    "target_sha256",
    "component",
    "partition",
)
VOTES = ("resolves", "faithful", "grammatical")


def encoded(obj):
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def publish(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        data.require(path.read_bytes() == content, f"Changed sealed file {path}")
    else:
        with path.open("xb") as f:
            f.write(content)


def lines(path):
    with path.open() as f:
        return list(map(json.loads, f))


def source(row):
    return {
        k: row[k]
        for k in (
            "id",
            "article_url",
            "title",
            "sections",
            "paragraph",
            "sentence",
            "span",
        )
    }


@lru_cache(maxsize=16384)
def visible(token):
    from scripts.natural_reason_data import word

    return bool(word(token))


def witnesses(row, target):
    a, z = row["span"]
    p = row["paragraph"]
    data.require(p[a:z] == row["sentence"], "Marked sentence")
    fields = {
        "title": row["title"],
        "section": " ".join(row["sections"]),
        "before": p[:a],
        "sentence": p[a:z],
        "after": p[z:],
    }
    fields = {k: v.split() for k, v in fields.items()}
    answer = target.split()
    edits = SequenceMatcher(
        None, fields["sentence"], answer, autojunk=False
    ).get_opcodes()
    runs = []
    for tag, _, _, lo, hi in edits:
        if tag not in {"replace", "insert"}:
            continue
        run = answer[lo:hi]
        match = next(
            (
                (key, index)
                for key, tokens in fields.items()
                for index in range(len(tokens) - len(run) + 1)
                if tokens[index : index + len(run)] == run
            ),
            None,
        )
        if match is None or not all(map(visible, run)):
            return []
        runs.append(dict(target=[lo, hi], field=match[0], offset=match[1]))
    return runs


def select():
    prep = data.read(data.PUBLIC / "preparation.json")
    for name in ("train.manifest.jsonl.gz", "audit_roster.json"):
        data.require(
            data.sha(data.PUBLIC / name) == prep["files_sha256"][name],
            "Upstream manifest",
        )
    with gzip.open(data.PUBLIC / "train.manifest.jsonl.gz") as f:
        manifest = {v["id"]: v for v in map(json.loads, f)}
    used = {
        manifest[v["id"]]["component"]
        for v in data.read(data.PUBLIC / "audit_roster.json")
    }
    rows = sorted(
        data.samples("train"),
        key=lambda r: (data.h("verified-decontext-1|" + r["id"]), r["id"]),
    )
    roster, packets = [], {p: [] for p in PARTITIONS}
    for category, limit in (("DONE", 256), ("UNNECESSARY", 128)):
        total = 0
        for r in rows:
            loc = manifest[r["id"]]
            if loc["component"] in used:
                continue
            for i, annotation in enumerate(r["annotations"]):
                if annotation["category"] != category:
                    continue
                target = (
                    annotation["decontextualized_sentence"]
                    if category == "DONE"
                    else r["sentence"]
                )
                evidence = witnesses(r, target) if category == "DONE" else []
                if category == "DONE" and not evidence:
                    continue
                s = source(r)
                part = PARTITIONS[len(roster) % len(PARTITIONS)]
                item = dict(
                    id=r["id"],
                    category=category,
                    annotation_index=i,
                    target_sha256=data.h(target),
                    source_sha256=data.sha256(encoded(s)).hexdigest(),
                    component=loc["component"],
                    partition=part,
                    witnesses=evidence,
                )
                roster.append(item)
                packets[part].append(item | s | dict(target=target, raw=loc["raw"]))
                used.add(loc["component"])
                total += 1
                break
            if total == limit:
                break
    for part, entries in packets.items():
        publish(WORK / f"packet_{part}.jsonl", b"".join(map(encoded, entries)))
    publish(PUBLIC / "roster.jsonl", b"".join(map(encoded, roster)))
    seals = dict(
        protocol_sha256=data.sha(PROTOCOL),
        preparation_sha256=data.sha(data.PUBLIC / "preparation.json"),
        roster_sha256=data.sha(PUBLIC / "roster.jsonl"),
        counts=dict(Counter(r["category"] for r in roster)),
        packet_sha256={p: data.sha(WORK / f"packet_{p}.jsonl") for p in PARTITIONS},
    )
    publish(PUBLIC / "selection.json", encoded(seals))


def seal():
    roster = lines(PUBLIC / "roster.jsonl")
    data.require(
        data.sha(PUBLIC / "roster.jsonl")
        == data.read(PUBLIC / "selection.json")["roster_sha256"],
        "Roster",
    )
    by_id = {}
    for p in PARTITIONS:
        assigned = [r for r in roster if r["partition"] == p]
        votes = lines(PUBLIC / f"review_{p}.jsonl")
        for item, decision in zip(assigned, votes, strict=True):
            data.require(
                all(decision[k] == item[k] for k in ("id", "target_sha256")),
                "Wrong assigned item",
            )
            data.require(
                all(type(decision[k]) is bool for k in VOTES), "Nonboolean vote"
            )
            data.require(
                isinstance(decision["reason"], str) and decision["reason"].strip(),
                "Missing reason",
            )
            data.require(item["id"] not in by_id, "Duplicate review")
            by_id[item["id"]] = (
                {k: item[k] for k in FIELDS}
                | {k: decision[k] for k in (*VOTES, "reason")}
                | {"accepted": all(decision[k] for k in VOTES)}
            )
    bank = [by_id[v["id"]] for v in roster]
    publish(PUBLIC / "bank.jsonl", b"".join(map(encoded, bank)))
    counts = {
        cat: dict(
            accepted=sum(v["accepted"] for v in bank if v["category"] == cat),
            total=sum(v["category"] == cat for v in bank),
        )
        for cat in ("DONE", "UNNECESSARY")
    }
    publish(
        PUBLIC / "receipt.json",
        encoded(
            dict(
                counts=counts,
                sha256={
                    name: data.sha(PUBLIC / name)
                    for name in (
                        "selection.json",
                        "roster.jsonl",
                        "bank.jsonl",
                        *(f"review_{p}.jsonl" for p in PARTITIONS),
                    )
                },
            )
        ),
    )


def samples(split="train"):
    data.require(split == "train", "Verified bank is training only")
    receipt = data.read(PUBLIC / "receipt.json")
    data.require(
        data.sha(PUBLIC / "bank.jsonl") == receipt["sha256"]["bank.jsonl"], "Bank hash"
    )
    bank = {r["id"]: r for r in lines(PUBLIC / "bank.jsonl") if r["accepted"]}
    for r in data.samples("train"):
        item = bank.pop(r["id"], None)
        if item is None:
            continue
        s = source(r)
        data.require(
            data.sha256(encoded(s)).hexdigest() == item["source_sha256"], "Source hash"
        )
        a = r["annotations"][item["annotation_index"]]
        data.require(a["category"] == item["category"], "Annotation class")
        (target,) = data.target_strings([a])
        data.require(data.h(target) == item["target_sha256"], "Target hash")
        yield s | dict(targets=[target], annotations=[a])
    data.require(not bank, "Missing accepted source")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["select", "seal"])
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    args = parser.parse_args()
    (select if args.step == "select" else seal)()
