"""Reserve masked internal meaning panels using only the source rosters."""

import argparse
from collections import defaultdict
from pathlib import Path

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.reserve_visual_derivative_assessment import (
    FIELDS,
    SPLITS,
    file_sha,
    read_rows,
    sha,
    source_bytes,
)

ROOT = Path("references/evidence")
DATA = ROOT / "definition_count_data"
OUT = ROOT / "definition_count_assessment"
PROTOCOL = Path("references/definition_count_assessment_protocol.md")


def rank(*fields):
    return sha("|".join(fields).encode("utf-8"))


def reserve(pin):
    require(file_sha(DATA / "preparation.json") == pin, "Wrong external source seal")
    prep = read(DATA / "preparation.json")
    files = {}
    for name in ("dev.sources.jsonl.gz", "test.sources.jsonl.gz", "panel.json"):
        files[name] = file_sha(DATA / name)
        require(files[name] == prep["files"][name], "Source seal: " + name)
    published = read(DATA / "panel.json")
    enrollment, counts = {}, {}
    groups_used = set()
    all_ids = set()
    for split in SPLITS:
        rows = read_rows(DATA / (split + ".sources.jsonl.gz"))
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            require(
                set(r).isdisjoint({"definitions", "target", "references", "senses"})
                and r["id"] not in all_ids,
                "Unexpected target fields or duplicate ID",
            )
            all_ids.add(r["id"])
            require(r["group"] not in groups_used, "Cross-split family")
            groups[r["group"]].append((i, r))
        groups_used.update(groups)

        def key(g):
            return rank("definition-count-panel-v1", split, g), g

        selected = []
        for g in sorted(groups, key=key)[:16]:
            i, r = min(
                groups[g],
                key=lambda v: (rank("definition-count-row-v1", v[1]["id"]), v[1]["id"]),
            )
            raw = source_bytes(r)
            require(
                sha(raw) == r["source"]
                and ink.read_source(raw) == {k: r[k] for k in FIELDS},
                "Source image roundtrip",
            )
            selected.append(
                dict(
                    id=r["id"],
                    group=g,
                    ordinal=i,
                    source=r["source"],
                    group_rank=key(g)[0],
                    row_rank=rank("definition-count-row-v1", r["id"]),
                )
            )
        require(
            [{k: r[k] for k in ("id", "group", "ordinal", "source")} for r in selected]
            == [
                {k: r[k] for k in ("id", "group", "ordinal", "source")}
                for r in published[split]
            ],
            "Independent panel disagrees",
        )
        enrollment[split] = selected
        counts[split] = dict(
            sources=len(rows), families=len(groups), panel=len(selected)
        )
    receipt = dict(
        preparation_sha256=pin,
        files=files,
        protocol_sha256=file_sha(PROTOCOL),
        assessor_sha256=file_sha(Path(__file__)),
        cases=enrollment,
        counts=counts,
    )
    save(OUT / "reservation.json", encode(receipt))
    print(file_sha(OUT / "reservation.json"), counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("preparation_sha256")
    reserve(p.parse_args().preparation_sha256)
