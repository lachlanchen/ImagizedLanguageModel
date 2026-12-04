"""Release private publisher references after authenticating the complete native panel."""

from zipfile import ZipFile

from scripts.etym import masked_count_definition_data as src
from scripts.etym.affix_definition_data import (
    check,
    digest,
    read,
    records,
    sha,
    validate_release,
)

AVAILABILITY = src.PUBLIC / "availability.json"
AVAILABILITY_SHA256 = "d666ad89c76747b37ce3c4beadb94960ee865aeaeba40b18b5562487745e8d96"
RESERVATION = (
    src.PUBLIC.with_name("masked_count_definition_assessment") / "reservation.json"
)
RESERVATION_SHA256 = "d16160b394fa70f6cfc15a0dffeeaab82883cde57db3c4cef59ac700da398308"
NATIVE = src.PUBLIC.with_name("masked_count_definition")
MODEL = src.data.ROOT / "models/masked_count_definition/fit.json"
AUTOREGRESSIVE = src.data.ROOT / "models/full_definition_count/fit.json"
AR_SHA256 = "27333c69e90fbd255051ef68635556e4069557063692df02825ca2a9c91bc9b1"
KEYS = ("id", "group", "split", "ordinal")
ARMS = {"infill", "left", "autoregressive"}


def verify_outputs(sources, availability, outputs, images):
    for original, eligible, row in zip(sources, availability, outputs, strict=True):
        check(
            all(row[k] == eligible[k] == original[k] for k in KEYS),
            "Wrong output identity",
        )
        check(
            row["source"] == original["source"]
            and images.read(row["source"] + ".png") == original["png"],
            "Source image mismatch",
        )
        check(set(row["arms"]) == ARMS, "Missing writer output")
        for arm in row["arms"].values():
            check(
                isinstance(arm["length"], int)
                and arm["length"] >= 0
                and isinstance(arm["text"], str)
                and bool(arm["stop"]),
                "Incomplete writer output",
            )
            h = arm["png"]
            check(digest(images.read(h + ".png")) == h, "Answer image mismatch")


def authenticate(external_sha256):
    eligibility = read(AVAILABILITY, AVAILABILITY_SHA256)
    check(
        eligibility["qualified"]
        and eligibility["sources_sha256"] == src.SOURCES_SHA256,
        "Missing qualification",
    )
    bound = {
        src.SOURCES: src.SOURCES_SHA256,
        AVAILABILITY: AVAILABILITY_SHA256,
        RESERVATION: RESERVATION_SHA256,
        MODEL: sha(MODEL),
        AUTOREGRESSIVE: AR_SHA256,
    }
    native = validate_release(
        NATIVE,
        external_sha256,
        {"emissions.jsonl.gz", "pixels.zip", "cost.json"},
        bound,
    )
    sources = (r for s in src.data.SPLITS for r in src.inputs(s))
    ledger = records(
        NATIVE / "emissions.jsonl.gz", native["files"]["emissions.jsonl.gz"]
    )
    with ZipFile(NATIVE / "pixels.zip") as images:
        ordered = sorted(eligibility["cases"], key=lambda r: (r["split"], r["ordinal"]))
        verify_outputs(sources, ordered, ledger, images)
    return eligibility


def references(split, freeze_sha256):
    """Return 24 records with definitions and parallel lists of original sense addresses."""
    check(split in src.data.SPLITS, "Unknown split")
    eligibility = authenticate(freeze_sha256)
    refs = list(
        records(
            src.PRIVATE / "references.jsonl.gz",
            eligibility["private_references_sha256"],
        )
    )
    for row, case in zip(refs, eligibility["cases"], strict=True):
        check(
            all(row[k] == case[k] for k in (*KEYS, "available", "rank"))
            and len(row["addresses"])
            == len(row["definitions"])
            == case["distinct_definitions"],
            "Detached private reference",
        )
        for wording, locations in zip(
            row["definitions"], row["addresses"], strict=True
        ):
            check(
                bool(locations)
                and all(
                    digest(wording.encode()) == v["utf8_sha256"]
                    and v["jsonl_sha256"] == case["jsonl"]["body_sha256"]
                    for v in locations
                ),
                "Detached original wording",
            )
    for row in refs:
        if row["split"] == split:
            yield {k: v for k, v in row.items() if k != "reviewed"}
