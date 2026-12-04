"""Enumerate and reserve morphological contrasts using the frozen request pages only."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

from ilm import derivative_ink as ink
from scripts.assess_visual_usage import encode, read, require, save
from scripts.etym import affix_definition_data as data
from scripts.reserve_visual_derivative_assessment import (
    SPLITS,
    compact,
    file_sha,
    sha,
    source_bytes,
)
from scripts.score_visual_derivative import RESERVATION, RESERVATION_SHA, zipped_rows

OUT = Path("references/evidence/visual_derivative_contrast")
PROTOCOL = Path("references/visual_derivative_contrast_protocol.md")
PROTOCOL_SHA = "948df4ad99de1b14887dbf70780ccccf1324e8c5240064401cfc88342e9fa0ac"


def sense_key(row):
    address = row["base_address"]
    return (
        row["group"],
        row["base"],
        row["base_gloss"],
        address["pos"],
        address["offset"],
        address["rank"],
    )


def enroll(split, rows, excluded):
    bins = defaultdict(list)
    for row in rows:
        if row["group"] not in excluded:
            bins[sense_key(row)].append(row)
    eligible = []
    grouped = defaultdict(list)
    for members in bins.values():
        for a, b in combinations(sorted(members, key=lambda r: r["id"].encode()), 2):
            if a["head"] == b["head"] or a["affix"] == b["affix"]:
                continue
            group = a["group"]
            pair = dict(
                split=split,
                group=group,
                base=a["base"],
                base_gloss=a["base_gloss"],
                base_address=a["base_address"],
                members=[
                    {k: r[k] for k in ("id", "head", "source", "affix")} for r in (a, b)
                ],
                pair_sha256=sha(
                    compact(
                        [
                            "visual-derivative-contrast-pair-v1",
                            split,
                            group,
                            a["id"],
                            b["id"],
                        ]
                    )
                ),
            )
            eligible.append(pair)
            grouped[group].append(pair)
    group_rank = {
        g: sha(compact(["visual-derivative-contrast-group-v1", split, g]))
        for g in grouped
    }
    ordered = sorted(grouped, key=lambda g: (group_rank[g], g.encode()))
    selected = []
    for g in ordered[:8]:
        best = min(
            grouped[g],
            key=lambda p: (
                p["pair_sha256"],
                tuple(r["id"].encode() for r in p["members"]),
            ),
        )
        selected.append(dict(best, group_sha256=group_rank[g]))
    eligible.sort(key=lambda p: (p["group"], tuple(r["id"] for r in p["members"])))
    return eligible, selected


def run():
    require(
        file_sha(PROTOCOL) == PROTOCOL_SHA and file_sha(RESERVATION) == RESERVATION_SHA,
        "Prospective protocol or original panel differs",
    )
    primary = read(RESERVATION)
    manifest = data.manifest()
    cases, counts, all_pairs = {}, {}, []
    for split in SPLITS:
        rows = list(data.inputs(split))
        by_id = {r["id"]: r for r in rows}
        require(len(by_id) == len(rows), "Duplicate input ID")
        excluded = {r["group"] for r in primary["cases"][split]}
        require(
            len(excluded) == 24 and excluded <= {r["group"] for r in rows},
            "Primary group overlap check failed",
        )
        eligible, selected = enroll(split, rows, excluded)
        all_pairs.extend(eligible)
        unique_ids = {m["id"] for p in eligible for m in p["members"]}
        for sid in sorted(unique_ids):
            r = by_id[sid]
            png = source_bytes(r)
            require(
                sha(png) == r["source"]
                and ink.read_source(png) == {k: r[k] for k in ink.FIELDS},
                "Eligible source pixels differ",
            )
        counts[split] = dict(
            roster=len(rows),
            excluded_primary_groups=len(excluded),
            remaining_sources=sum(r["group"] not in excluded for r in rows),
            remaining_groups=len({r["group"] for r in rows} - excluded),
            eligible_pairs=len(eligible),
            eligible_sources=len(unique_ids),
            eligible_groups=len({p["group"] for p in eligible}),
            selected_pairs=len(selected),
            selected_sources=2 * len(selected),
            shortfall=8 - len(selected),
        )
        cases[split] = selected
    census = OUT / "eligible_pairs.jsonl.gz"
    save(census, zipped_rows(all_pairs))
    result = dict(
        preparation_sha256=data.PREPARATION_SHA256,
        primary_reservation_sha256=RESERVATION_SHA,
        protocol_sha256=PROTOCOL_SHA,
        source_hashes={s: manifest["files"][s + ".sources.jsonl.gz"] for s in SPLITS},
        eligible_pairs_sha256=file_sha(census),
        scorer_sha256=file_sha(Path(__file__)),
        counts=counts,
        cases=cases,
    )
    save(OUT / "reservation.json", encode(result))
    print(file_sha(OUT / "reservation.json"), counts)


if __name__ == "__main__":
    run()
