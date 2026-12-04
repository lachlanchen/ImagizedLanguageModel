"""Reserve the external meaning panel using public source bytes alone."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts import assess_visual_usage as audit
from scripts.reserve_visual_sentence_translation import ROOT, checked

PROTOCOL = ROOT / "references/visual_ordered_translation_assessment_protocol.md"
PROTOCOL_SHA = "96b0517cda00d5243d70edb6a6fab0cff615de2d22828c23479523d911a5f1a1"
SOURCES = ROOT / "references/evidence/fresh_translation_sources"
OLD = ROOT / "references/evidence/visual_translation_partition"
PUBLIC = ROOT / "references/evidence/visual_ordered_translation_assessment"
PREFIX = "ordered-translation-meaning-v1"
OLD_ROSTER_SHA = "9226f653b720fde6f5c73a89152e5da14ffa082630d00913ff36237ed92d601f"


def select(rows):
    def priority(row):
        fields = (PREFIX, row["domain"], row["component"], row["id"])
        return sha256("|".join(fields).encode()).digest(), row["id"]

    audit.require(len({r["id"] for r in rows}) == len(rows), "Repeated source ID")
    selected = []
    used = set()
    for row in sorted(rows, key=priority):
        family = row["domain"], row["component"]
        if family not in used:
            selected.append(
                {k: row[k] for k in ("id", "domain", "component", "png_sha256")}
            )
            used.add(family)
            if len(selected) == 32:
                break
    audit.require(len(selected) == 32, "Fewer than 32 independent components")
    return selected


def ink_keys(blob):
    with Image.open(BytesIO(blob)) as im:
        audit.require(
            im.format == "PNG" and im.mode == "L" and im.height == 32,
            "Invalid native PNG",
        )
        if im.width == 1:
            audit.require(im.getextrema() == (255, 255), "Malformed empty strip")
            return ()
        audit.require(im.width % 32 == 0, "Partial glyph")
        ink = im.point(tuple(reversed(range(256))))
        return tuple(
            sha256(ink.crop((x, 0, x + 32, 32)).tobytes()).hexdigest()
            for x in range(0, ink.width, 32)
        )


def reserve(preparation_sha, roster_sha, archive_sha):
    checked(PROTOCOL, PROTOCOL_SHA)
    prep = json.loads(checked(SOURCES / "preparation.json", preparation_sha))
    rows = list(
        map(json.loads, checked(SOURCES / "sources.jsonl", roster_sha).splitlines())
    )
    # The signed source release owns both digests; no private target file is read.
    audit.require(
        prep["files"]["sources.jsonl"] == roster_sha
        and prep["files"]["sources.zip"] == archive_sha,
        "Source payloads lack preparation binding",
    )
    old = list(
        map(json.loads, checked(OLD / "sources.jsonl", OLD_ROSTER_SHA).splitlines())
    )
    prior = {row["zh_ink"] for row in old}
    panel = select(rows)
    audit.require(
        all(row["zh_ink"] not in prior for row in rows),
        "Previous validation source appears",
    )
    audit.require(
        len({r["zh_ink"] for r in rows}) == len(rows), "Duplicate external source ink"
    )
    archive = checked(SOURCES / "sources.zip", archive_sha)
    with ZipFile(BytesIO(archive)) as z:
        names = [r["member"] for r in rows]
        audit.require(
            len(set(names)) == len(names) and sorted(z.namelist()) == sorted(names),
            "Archive roster",
        )
        ink_rows = set()
        for row in rows:
            raw = z.read(row["member"])
            keys = ink_keys(raw)
            audit.require(
                sha256(raw).hexdigest() == row["png_sha256"] and keys,
                "Unbound source PNG",
            )
            audit.require(
                sha256(bytes.fromhex("".join(keys))).hexdigest() == row["zh_ink"],
                "Source ink signature differs",
            )
            audit.require(keys not in ink_rows, "Repeated decoded source")
            ink_rows.add(keys)
    receipt = dict(
        protocol_sha256=PROTOCOL_SHA,
        preparation_sha256=preparation_sha,
        roster_sha256=roster_sha,
        archive_sha256=archive_sha,
        previous_roster_sha256=OLD_ROSTER_SHA,
        prefix=PREFIX,
        population=len(rows),
        domains=dict(Counter(r["domain"] for r in rows)),
        panel=panel,
    )
    path = PUBLIC / "reservation.json"
    audit.save(path, audit.encode(receipt))
    print(audit.hashfile(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preparation", "roster", "archive"):
        parser.add_argument("--" + key + "-sha256", required=True)
    args = parser.parse_args()
    reserve(args.preparation_sha256, args.roster_sha256, args.archive_sha256)
