"""Reserve both complete held cohorts and locate exact-shape donors using source metadata."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import groupby
from zipfile import ZipFile
import json

import numpy as np
from PIL import Image

from scripts import assess_visual_usage as audit
from scripts.reserve_visual_sentence_translation import ROOT, checked

PROTOCOL = ROOT / "references/obimd_sign_pair_assessment_protocol.md"
PROTOCOL_SHA = "ae3ae47f78edd9d1b20e021bee616a423d2d9dc6520b4fb8a447f98f53bb2ab4"
PUBLIC = ROOT / "references/evidence/obimd_sign_pair_assessment"
DATA = ROOT / "references/evidence/obimd_gap_data"


def read_native(raw):
    """Return slot kind and original packed ink, using exact gray values."""
    with Image.open(BytesIO(raw)) as image:
        audit.require(
            image.format == "PNG"
            and image.mode == "L"
            and image.height == 64
            and image.width >= 64
            and image.width % 64 == 0,
            "Invalid native strip",
        )
        cells = np.asarray(image).reshape(64, -1, 64).transpose(1, 0, 2)
        result = []
        for cell in cells:
            if np.all(cell == 127):
                result.append(("mask", None))
            else:
                audit.require(
                    np.all((cell == 255) | (cell == 0)), "Nonbinary facsimile cell"
                )
                kind = "ink" if np.any(cell == 0) else "missing"
                result.append((kind, np.packbits(cell == 0).tobytes()))
        return result


def verify_source(raw, length, mask):
    cells = read_native(raw)
    audit.require(
        len(cells) == length
        and 0 < mask
        and mask + 2 < length
        and [i for i, (kind, _) in enumerate(cells) if kind == "mask"]
        == [mask, mask + 1]
        and all(cells[i][0] == "ink" for i in (mask - 1, mask + 2)),
        "Broken mask or native flank",
    )
    return cells


def donors(rows):
    groups = defaultdict(list)
    mapping = {}
    for r in rows:
        groups[r["length"], r["mask"]].append(r)
    for group in groups.values():
        pivot = next(
            (i for i, r in enumerate(group) if r["piece"] != group[i - 1]["piece"]),
            None,
        )
        if pivot is None:
            mapping.update((r["id"], None) for r in group)
            continue
        cycle = group[pivot:] + group[:pivot]
        streaks = [list(block) for _, block in groupby(cycle, key=lambda r: r["piece"])]
        for i, streak in enumerate(streaks):
            donor = streaks[(i + 1) % len(streaks)][0]["id"]
            mapping.update((r["id"], donor) for r in streak)
    return mapping


def cohort(split, prep, data_sha):
    from scripts.etym import obimd_gap_data as source

    path = DATA / (split + ".sources.jsonl.gz")
    manifest = list(map(json.loads, gzip.decompress(path.read_bytes()).splitlines()))
    mh = audit.hashfile(path)
    audit.require(mh == prep["files"][path.name], "Unsigned source roster")
    addresses = [(r["piece"].encode(), r["line"], r["group"]) for r in manifest]
    audit.require(
        addresses == sorted(set(addresses)), "Duplicate or disordered release address"
    )
    archive_path = DATA / (split + ".sources.zip")
    audit.require(
        audit.hashfile(archive_path) == prep["files"][archive_path.name],
        "Unsigned source PNGs",
    )
    rows = []
    with ZipFile(archive_path) as archive:
        for r, s in zip(manifest, source.inputs(split), strict=True):
            audit.require(
                s.id == r["id"]
                and s.piece == r["piece"]
                and s.component == r["component"]
                and s.mask_start == r["mask_start"]
                and s.group == r["group"],
                "Source roster mismatch",
            )
            audit.require(archive.read(r["member"]) == s.png, "Source PNG bytes differ")
            digest = sha256(s.png).hexdigest()
            audit.require(
                digest == r["png_sha256"] and s.positions == r["positions"],
                "Source PNG is absent from public roster row",
            )
            cells = verify_source(s.png, s.positions, s.mask_start)
            audit.require(
                [
                    sha256(bits).hexdigest() if kind == "ink" else None
                    for kind, bits in cells
                ]
                == r["cells"],
                "Original visible crops differ",
            )
            rows.append(
                dict(
                    id=s.id,
                    piece=s.piece,
                    group=s.group,
                    component=s.component,
                    length=s.positions,
                    mask=s.mask_start,
                    source=digest,
                )
            )
    audit.require(
        rows and len(rows) == len({r["id"] for r in rows}),
        "Empty or duplicate source roster",
    )
    held_pieces = {r["piece"] for r in rows}
    held_components = {r["component"] for r in rows}
    assigned = donors(rows)
    for r in rows:
        r["donor_id"] = assigned[r["id"]]
    bins = defaultdict(list)
    for r in rows:
        bins[r["length"], r["mask"]].append(r)
    strata = [
        dict(
            length=size,
            mask=offset,
            groups=len(group),
            pieces=len({r["piece"] for r in group}),
            feasible=sum(r["donor_id"] is not None for r in group),
        )
        for (size, offset), group in sorted(bins.items())
    ]
    return dict(
        split=split,
        protocol_sha256=PROTOCOL_SHA,
        preparation_sha256=data_sha,
        source_roster_sha256=mh,
        groups=len(rows),
        pieces=len(held_pieces),
        components=len(held_components),
        exchangeable=sum(v is not None for v in assigned.values()),
        shape_strata=strata,
        cases=rows,
    )


def reserve(data_sha):
    checked(PROTOCOL, PROTOCOL_SHA)
    prep = json.loads(checked(DATA / "preparation.json", data_sha))
    panels = {split: cohort(split, prep, data_sha) for split in ("dev", "test")}
    train_path = DATA / "train.sources.jsonl.gz"
    train = map(
        json.loads,
        gzip.decompress(
            checked(train_path, prep["files"][train_path.name])
        ).splitlines(),
    )
    keys = ("piece", "component", "source")
    sets = {key: set() for key in keys}
    for row in train:
        for key in keys:
            sets[key].add(row["png_sha256" if key == "source" else key])
    for key in keys:
        dev, test = ({r[key] for r in panel["cases"]} for panel in panels.values())
        audit.require(
            dev.isdisjoint(test) and sets[key].isdisjoint(dev | test),
            "Overlap among TRAIN/DEV/TEST for " + key,
        )
    for split, panel in panels.items():
        panel.update(
            fit_pieces=len(sets["piece"]), fit_components=len(sets["component"])
        )
        path = PUBLIC / (
            "reservation.json" if split == "dev" else "test_reservation.json"
        )
        audit.save(path, audit.encode(panel))
        print(
            split,
            panel["groups"],
            panel["pieces"],
            panel["exchangeable"],
            audit.hashfile(path),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation-sha256", required=True)
    reserve(p.parse_args().preparation_sha256)
