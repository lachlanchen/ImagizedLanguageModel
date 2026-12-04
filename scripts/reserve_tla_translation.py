"""Reserve complete TLA cohorts and independently sample distinct components before fitting."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts import assess_visual_usage as audit
from scripts.reserve_visual_sentence_translation import ROOT, checked

PUB = ROOT / "references/evidence/tla_translation_assessment"
DATA = ROOT / "references/evidence/tla_translation_data"
PROTOCOL = ROOT / "references/tla_translation_assessment_protocol.md"
PROTOCOL_SHA = "02998ee3a8c962211df89455b1b8d0c7491345d0388a02f93c18f6aefdbb72ff"
SPLITS = {"dev": "", "test": "test_"}
BLANK = sha256(bytes(1024)).hexdigest()


def select(rows, split, salt, limit):
    def priority(r):
        raw = json.dumps(
            [salt, split, r["component"], r["id"]],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        return sha256(raw).digest(), r["id"]

    keep = []
    used = set()
    for r in sorted(rows, key=priority):
        if r["component"] not in used:
            keep.append(r)
            used.add(r["component"])
            if len(keep) == limit:
                break
    return keep


def decode(raw):
    with Image.open(BytesIO(raw)) as im:
        audit.require(
            im.format == "PNG" and im.mode == "L" and im.height == 32,
            "Unexpected native image format",
        )
        if im.width == 1:
            audit.require(im.getextrema() == (255, 255), "Malformed empty answer")
            return ()
        audit.require(im.width % 32 == 0, "Nonintegral cell count")
        ink = im.point(tuple(range(255, -1, -1)))
        words = [[]]
        for x in range(0, im.width, 32):
            key = sha256(ink.crop((x, 0, x + 32, 32)).tobytes()).hexdigest()
            if key == BLANK:
                words.append([])
            else:
                words[-1].append(key)
        return tuple(map(tuple, words))


def reserve(prep_sha):
    from scripts.etym import tla_translation_data as data

    checked(PROTOCOL, PROTOCOL_SHA)
    prep = json.loads(checked(DATA / "preparation.json", prep_sha))
    receipts = {}
    for split, prefix in SPLITS.items():
        manifest, archive = (
            DATA / (split + name) for name in (".sources.jsonl.gz", ".sources.zip")
        )
        roster_sha, zip_sha = (prep["files"][p.name] for p in (manifest, archive))
        rows = list(
            map(json.loads, gzip.decompress(checked(manifest, roster_sha)).splitlines())
        )
        cases = []
        with ZipFile(BytesIO(checked(archive, zip_sha))) as z:
            for r, s in zip(rows, data.inputs(split), strict=True):
                h = sha256(s.png).hexdigest()
                audit.require(
                    r["id"] == s.id
                    and r["component"] == s.component
                    and h == r["png_sha256"]
                    and z.read(r["member"]) == s.png
                    and decode(s.png) == s.source,
                    "Source enrollment mismatch",
                )
                cases.append(
                    dict(
                        id=s.id,
                        component=s.component,
                        corpus=s.corpus,
                        row=s.row,
                        source=h,
                        png_sha256=h,
                    )
                )
        audit.require(
            len(cases) == 128
            and all(len({r[k] for r in cases}) == 128 for k in ("id", "source")),
            "Incomplete or duplicate cohort",
        )
        for i, r in enumerate(cases):
            r["donor_id"] = cases[(i + 1) % len(cases)]["id"]
        panel = select(cases, split, "tla-meaning-v1", 24)
        receipts[split] = dict(
            split=split,
            population=len(cases),
            cases=cases,
            panel=panel,
            protocol_sha256=PROTOCOL_SHA,
            preparation_sha256=prep_sha,
            roster_sha256=roster_sha,
            archive_sha256=zip_sha,
        )
    for key in ("id", "source", "component"):
        dev, test = ({r[key] for r in p["cases"]} for p in receipts.values())
        audit.require(dev.isdisjoint(test), "DEV/TEST overlap in " + key)
    for split, receipt in receipts.items():
        out = PUB / (SPLITS[split] + "reservation.json")
        audit.save(out, audit.encode(receipt))
        print(split, len(receipt["panel"]), audit.hashfile(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation-sha256", required=True)
    reserve(p.parse_args().preparation_sha256)
