"""Authenticated source iterators for the count writer's internal family split."""

from zipfile import ZipFile

from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old

PUBLIC = old.PUBLIC.with_name("definition_count_data")
PRIVATE = old.PRIVATE.with_name("definition_count_data")
RECEIPT = PUBLIC / "preparation.json"
PREPARATION_SHA256 = "fae4324199ace8bfaf238057e0b5dfc7343f52cb589947fa01e6c1dcdb117523"
NATIVE = PUBLIC.with_name("definition_count_writer")
RESERVATION = PUBLIC.with_name("definition_count_assessment") / "reservation.json"
RESERVATION_SHA256 = "65756e926d416e5fa28108f69d63b031e590fce13ff4424d6e30b469713fb747"
PROTOCOL = old.ROOT / "references/definition_count_writer_protocol.md"
FIT = old.ROOT / "models/definition_count_writer/fit.json"
SPLITS = ("dev", "test")
ARMS = {"ordered", "bag", "exchanged", "plain", "base"}
_external_seal = None


def manifest():
    return old.read(RECEIPT, PREPARATION_SHA256)


def train():
    """Yield admitted TRAIN records in original FIT order, including definitions."""
    name = "train.jsonl.gz"
    yield from old.records(PUBLIC / name, manifest()["files"][name])


def sources(split):
    """Yield original four fields, PNG digest, ID and family; no target fields."""
    old.check(split in SPLITS, "Expected dev or test")
    name = split + ".sources.jsonl.gz"
    yield from old.records(PUBLIC / name, manifest()["files"][name])


def _verify_panel(split, cases, files):
    ranked = list(sources(split))
    name = split + ".emissions.jsonl.gz"
    rows = list(old.records(NATIVE / name, files[name]))
    old.check(len(cases) == len(rows) == 16, "Incomplete " + split + " panel")
    with ZipFile(NATIVE / (split + ".pixels.zip")) as z:
        for selection, row in zip(cases, rows, strict=True):
            ordinal = selection["ordinal"]
            old.check(0 <= ordinal < len(ranked), "Invalid source ordinal")
            recipient = ranked[ordinal]
            for k in ("id", "source", "group"):
                old.check(
                    selection[k] == row[k] == recipient[k], "Changed recipient " + k
                )
            donor = next(
                ranked[(ordinal + step) % len(ranked)]
                for step in range(1, len(ranked))
                if ranked[(ordinal + step) % len(ranked)]["group"] != recipient["group"]
            )
            swapped = ink.source(
                recipient["head"],
                recipient["base"],
                recipient["affix"],
                donor["base_gloss"],
            )
            old.check(
                row["donor_id"] == donor["id"]
                and old.digest(swapped) == row["exchanged_source"],
                "Exchanged input disagrees with the source roster",
            )
            old.check(set(row["arms"]) == ARMS, "Incomplete joint release arms")
            images = {row["source"], row["exchanged_source"]}
            for arm in row["arms"].values():
                old.check(
                    arm["stop"] in {"eos", "cap", "empty"}
                    and arm["length"] == len(arm["text"].split()),
                    "Incomplete terminal output",
                )
                images.add(arm["png"])
            for key in images:
                old.check(
                    old.digest(z.read(key + ".png")) == key, "Output image changed"
                )


def _authenticate(pin):
    old.check(
        isinstance(pin, str) and len(pin) == 64,
        "Supply the external joint output SHA-256 before accessing references",
    )
    # Reject an incorrect external seal before following any path it names.
    seal = old.read(NATIVE / "freeze.json", pin)
    expected = {RECEIPT: PREPARATION_SHA256, RESERVATION: RESERVATION_SHA256}
    for path in (PROTOCOL, FIT):
        key = str(path.relative_to(old.ROOT))
        old.check(key in seal["bindings"], "Missing joint release binding for " + key)
        expected[path] = seal["bindings"][key]
    required = {
        s + suffix for s in SPLITS for suffix in (".emissions.jsonl.gz", ".pixels.zip")
    }
    seal = old.validate_release(NATIVE, pin, required, expected)
    reservation = old.read(RESERVATION, expected[RESERVATION])
    old.check(
        reservation["preparation_sha256"] == PREPARATION_SHA256, "Wrong assessment data"
    )
    panels = old.read(PUBLIC / "panel.json", manifest()["files"]["panel.json"])
    for split in SPLITS:
        cases = reservation["cases"][split]
        old.check(
            panels[split]
            == [
                {k: case[k] for k in ("id", "group", "ordinal", "source")}
                for case in cases
            ],
            "Changed assessment representatives",
        )
        _verify_panel(split, cases, seal["files"])


def authorize_references(external_sha256):
    """Verify both terminal panels and retain the caller-supplied seal in this process."""
    global _external_seal
    _external_seal = None
    _authenticate(external_sha256)
    _external_seal = external_sha256


def references(split, freeze_sha256=None):
    """Yield every retained reference in the split, after rechecking both panels."""
    old.check(split in SPLITS, "Expected dev or test")
    pin = _external_seal if freeze_sha256 is None else freeze_sha256
    _authenticate(pin)
    name = split + ".references.jsonl.gz"
    yield from old.records(PRIVATE / name, manifest()["private"][name])
