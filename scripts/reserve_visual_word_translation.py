"""Seal a new 32-component reading panel from Chinese source pixels only."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

from scripts import assess_visual_usage as a
from scripts import reserve_visual_ordered_translation as old

ROOT = old.ROOT
PUBLIC = ROOT / "references/evidence/visual_word_translation_assessment"
SOURCES = ROOT / "references/evidence/word_translation_sources"
PROTOCOL = ROOT / "references/visual_word_translation_assessment_protocol.md"
PROTOCOL_SHA = "18462a2329b22f7711c3a718400ed4ef63814dca7b129a1f641bfd814d6095fb"
SALT = "word-image-translation-meaning-v1"
PREVIOUS_SHA = "448553a902aa16363206c9be9f2e4e63a83d80ca2bb74c7daef26a61c21dae03"
OLD_DEV = "aa0d94b9355314ab6993cfb0a49f23a79a35e6c00620257689c0f39c5953493d"


def roster(path, digest):
    return list(map(json.loads, old.checked(path, digest).splitlines()))


def select(rows):
    def rank(r):
        raw = "|".join((SALT, r["domain"], r["component"], r["id"])).encode()
        return sha256(raw).digest(), r["id"]

    seen = set()
    selected = []
    for r in sorted(rows, key=rank):
        family = r["domain"], r["component"]
        if family not in seen:
            seen.add(family)
            selected.append(
                {k: r[k] for k in ("id", "domain", "component", "png_sha256")}
            )
            if len(selected) == 32:
                break
    a.require(len(selected) == 32, "Insufficient fresh components")
    return selected


def reserve(prep_sha):
    old.checked(PROTOCOL, PROTOCOL_SHA)
    prep = json.loads(old.checked(SOURCES / "preparation.json", prep_sha))
    files = prep["files"]
    rows = roster(SOURCES / "sources.jsonl", files["sources.jsonl"])
    prior = roster(old.SOURCES / "sources.jsonl", PREVIOUS_SHA)
    internal = roster(old.OLD / "sources.jsonl", old.OLD_ROSTER_SHA)
    a.require(
        len(rows) == 128
        and len({r["id"] for r in rows}) == 128
        and len({r["component"] for r in rows}) == 128,
        "Incomplete or repeated population",
    )
    for key in ("id", "zh_ink", "png_sha256"):
        a.require(
            {r[key] for r in rows}.isdisjoint(r[key] for r in prior + internal),
            "Prior source " + key,
        )
    a.require(
        {r["component"] for r in rows}.isdisjoint(r["component"] for r in prior),
        "Prior external family",
    )
    with ZipFile(
        BytesIO(old.checked(SOURCES / "sources.zip", files["sources.zip"]))
    ) as z:
        a.require(
            sorted(z.namelist()) == sorted(r["member"] for r in rows),
            "Archive differs from roster",
        )
        for r in rows:
            b = z.read(r["member"])
            keys = old.ink_keys(b)
            a.require(
                keys
                and sha256(b).hexdigest() == r["png_sha256"]
                and sha256(bytes.fromhex("".join(keys))).hexdigest() == r["zh_ink"],
                "Unbound Chinese source",
            )
    old.checked(SOURCES / "kaikki_dev.json", OLD_DEV)
    receipt = dict(
        protocol_sha256=PROTOCOL_SHA,
        preparation_sha256=prep_sha,
        roster_sha256=files["sources.jsonl"],
        archive_sha256=files["sources.zip"],
        previous_external_roster_sha256=PREVIOUS_SHA,
        previous_internal_roster_sha256=old.OLD_ROSTER_SHA,
        kaikki_projection_sha256=OLD_DEV,
        prefix=SALT,
        population=len(rows),
        panel=select(rows),
    )
    path = PUBLIC / "reservation.json"
    a.save(path, a.encode(receipt))
    print(a.hashfile(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation-sha256", required=True)
    reserve(p.parse_args().preparation_sha256)
