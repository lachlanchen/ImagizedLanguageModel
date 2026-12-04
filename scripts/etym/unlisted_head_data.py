"""Authenticated head-only inputs and a separate diagnostic of attested formations."""

import json
from zipfile import ZipFile

from scripts.etym.affix_definition_data import ROOT, check, digest, read, sha

PUBLIC = ROOT / "references/evidence/unlisted_head_cohort"
RESERVATION = PUBLIC / "reservation.json"
RESERVATION_SHA256 = "ed76fb324ec96ca39a13579910b2184497ca6177ab200a872677ae9425e7be53"


def inputs(split):
    """Yield {id,group,split,rank,ordinal,source,member,...,png:bytes}. Predict from png alone."""
    check(split in ("dev", "test"), "Unknown split")
    roster = read(RESERVATION, RESERVATION_SHA256)
    zpath = PUBLIC / "sources.zip"
    check(sha(zpath) == roster["pixels_sha256"], "Wrong source bank")
    with ZipFile(zpath) as z:
        check(
            z.namelist() == [r["member"] for r in roster["cases"]],
            "Source addresses changed",
        )
        for r in roster["cases"]:
            if r["split"] == split:
                png = z.read(r["member"])
                check(digest(png) == r["source"], "Source bytes differ")
                yield r | {"png": png}


def attestations(split):
    """The supplied-analysis diagnostic only. Includes head, base, affix and [first POS, offset]."""
    check(split in ("dev", "test"), "Unknown split")
    roster = read(RESERVATION, RESERVATION_SHA256)
    path = PUBLIC / "formation.jsonl"
    check(sha(path) == roster["private_formation_sha256"], "Formation address mismatch")
    for r, case in zip(
        map(json.loads, path.read_bytes().splitlines()), roster["cases"], strict=True
    ):
        check(all(r[k] == v for k, v in case.items()), "Detached formation")
        if r["split"] == split:
            yield r
