"""Access the 48 private dictionary references only after the joint native and Qwen freezes."""

import gzip
import json
from zipfile import ZipFile

from scripts.etym import unlisted_head_data as src
from scripts.etym.affix_definition_data import (
    check,
    digest,
    read,
    records,
    validate_release,
)

AVAILABILITY = src.PUBLIC / "availability.json"
AVAILABILITY_SHA256 = "326b009f760d3e7fb8655831757efd63d881a61c20358bd58b496049767b5a8d"
PAGES = src.PUBLIC.with_name("unlisted_head_pages")
PAGES_SHA256 = "3d472537166c2292be4465dbff0a76ff6f6a89245afc6871b564550791deacc9"
NATIVE = src.PUBLIC.with_name("unlisted_head_writing")
QWEN = src.PUBLIC.with_name("unlisted_head_qwen")
PRIVATE = src.ROOT / "artifacts/unlisted_head_cohort/references.jsonl.gz"


def read_lines(path):
    with gzip.open(path, "rb") as stream:
        return list(map(json.loads, stream))


def authenticate(native_sha256, qwen_sha256):
    eligibility = read(AVAILABILITY, AVAILABILITY_SHA256)
    check(
        eligibility["qualified"]
        and eligibility["reservation_sha256"] == src.RESERVATION_SHA256,
        "Source qualification missing",
    )
    bound = {src.RESERVATION: src.RESERVATION_SHA256}
    validate_release(PAGES, PAGES_SHA256, {"pages.jsonl.gz", "pixels.zip"}, bound)
    bound |= {PAGES / "freeze.json": PAGES_SHA256, AVAILABILITY: AVAILABILITY_SHA256}
    validate_release(NATIVE, native_sha256, {"emissions.jsonl.gz", "pixels.zip"}, bound)
    validate_release(
        QWEN,
        qwen_sha256,
        {"responses.json", "pixels.zip", "raw.zip", "cost.json"},
        bound | {NATIVE / "freeze.json": native_sha256},
    )
    sources = [r for s in ("dev", "test") for r in src.inputs(s)]
    pages = read_lines(PAGES / "pages.jsonl.gz")
    outputs = read_lines(NATIVE / "emissions.jsonl.gz")
    responses = json.loads((QWEN / "responses.json").read_bytes())["cases"]
    with ZipFile(PAGES / "pixels.zip") as pages_zip, ZipFile(
        NATIVE / "pixels.zip"
    ) as natives, ZipFile(QWEN / "pixels.zip") as large:
        for original, available, page, output, response in zip(
            sources, eligibility["cases"], pages, outputs, responses, strict=True
        ):
            identity = ["id", "group", "split", "ordinal"]
            for row in (available, page, output, response):
                check(
                    all(row[k] == original[k] for k in identity),
                    "Released row identity changed",
                )
            check(
                page["head_png"]
                == output["head_png"]
                == response["head_png"]
                == original["source"]
                and page["page_png"] == output["page_png"] == response["page_png"],
                "Different source images",
            )
            check(
                pages_zip.read(original["source"] + ".png") == original["png"],
                "Original head mismatch",
            )
            for h in (page["page_png"], page["attested_page_png"]):
                if h is not None:
                    check(
                        digest(pages_zip.read(h + ".png")) == h, "Page image mismatch"
                    )
            for arm_set, row, archive in (
                ({"masked", "edit", "base", "attested"}, output, natives),
                ({"head", "page"}, response, large),
            ):
                check(set(row["arms"]) == arm_set, "Incomplete arm roster")
                for arm in row["arms"].values():
                    h = arm["png"]
                    check(digest(archive.read(h + ".png")) == h, "Wrong answer pixels")
    return eligibility


def references(split, native_sha256, qwen_sha256):
    """Yield all 24 rows in ordinal order. definitions=[] for unavailable cases."""
    check(split in ("dev", "test"), "Unknown split")
    eligibility = authenticate(native_sha256, qwen_sha256)
    all_refs = list(records(PRIVATE, eligibility["private_references_sha256"]))
    for r, a in zip(all_refs, eligibility["cases"], strict=True):
        check(
            all(r[k] == a[k] for k in ("id", "group", "split", "ordinal", "available"))
            and len(r["definitions"])
            == len(r["addresses"])
            == a["distinct_definitions"],
            "Detached private senses",
        )
    for r in all_refs:
        if r["split"] == split:
            yield {k: v for k, v in r.items() if k != "reviewed"}
