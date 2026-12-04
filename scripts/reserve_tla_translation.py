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
ORIGINAL = ROOT / "references/evidence/tla_translation_data"
DATA = ROOT / "references/evidence/tla_translation_data_64"
PROTOCOL = ROOT / "references/tla_translation_assessment_protocol.md"
PROTOCOL_SHA = "02b51deea56721fe977c2fe7d2d57b47166f31558174e76c40debaf3f54a4717"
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
    original = json.loads(
        checked(
            ORIGINAL / "preparation.json",
            "26aaaa9412c443d13acf0ef9511a4afe02b7a1d6560059cf0786480aa7298b56",
        )
    )
    receipts = {}
    for split, prefix in SPLITS.items():
        manifest, archive = (
            DATA / (split + name) for name in (".sources.jsonl.gz", ".sources.zip")
        )
        roster_sha, zip_sha = (prep["files"][p.name] for p in (manifest, archive))
        rows = list(
            map(json.loads, gzip.decompress(checked(manifest, roster_sha)).splitlines())
        )
        earlier = list(
            map(
                json.loads,
                gzip.decompress(
                    checked(ORIGINAL / manifest.name, original["files"][manifest.name])
                ).splitlines(),
            )
        )
        audit.require(
            len(earlier) == 107 and rows == earlier[:64],
            "Not the amended prefix of original enrollment",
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
            len(cases) == 64
            and all(
                len({r[k] for r in cases}) == 64 for k in ("id", "source", "component")
            ),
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
