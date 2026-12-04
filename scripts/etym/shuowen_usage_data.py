"""Two native source images per Shuowen family, with a separate guarded label join."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from scripts.etym import shuowen_codh_source as codh
from scripts.etym import shuowen_seal_gloss_data as old

PUBLIC = codh.ROOT / "references/evidence/shuowen_usage_data"
PRIVATE = codh.ROOT / "artifacts/shuowen_usage_data"
RECEIPT = PUBLIC / "preparation.json"
CELL = 32
INVERT = bytes(range(255, -1, -1))
MASK_TILE = bytes([128]) * CELL**2
MASK_KEY = sha256(MASK_TILE).hexdigest()
COUNTS = {"fit": 345, "dev": 40, "test": 41}


def read_context(png):
    """Return one opaque ink SHA per 32px cell, with exactly one MASK_KEY."""
    with Image.open(BytesIO(png)) as image:
        codh.check(
            image.format == "PNG"
            and image.mode == "L"
            and image.height == CELL
            and image.width > 0
            and image.width % CELL == 0,
            "Malformed native strip",
        )
        keys = tuple(
            sha256(
                image.crop((x, 0, x + CELL, CELL)).tobytes().translate(INVERT)
            ).hexdigest()
            for x in range(0, image.width, CELL)
        )
    codh.check(keys.count(MASK_KEY) == 1, "Expected one physical mask")
    return keys


PREPARATION_SHA = "55e4002c9622b7109d8a0ed2d3ba367759e34e8908829f30ced46955a7eaa2a1"


def _receipt():
    raw = RECEIPT.read_bytes()
    codh.check(codh.digest(raw) == PREPARATION_SHA, "Source preparation changed")
    return json.loads(raw)


def _rows(split):
    rec = _receipt()
    name = "fit.jsonl.gz" if split == "fit" else f"{split}.sources.jsonl.gz"
    codh.checked_file(PUBLIC / name, rec["files"][name])
    rows = old.read_jsonl(PUBLIC / name)
    codh.check(
        len(rows) == len({r["group"] for r in rows}) == COUNTS[split]
        and all(r["split"] == split and r["ordinal"] == i for i, r in enumerate(rows)),
        "Wrong enrollment",
    )
    return rows


def _images(split):
    path = PUBLIC / "contexts.zip"
    codh.checked_file(path, _receipt()["files"][path.name])
    with codh.crop_archive() as load, ZipFile(path) as z:
        for row in _rows(split):
            jpeg = load(row["id"])
            codh.check(
                sha256(jpeg).hexdigest() == row["source"], "Different pictured head"
            )
            png = None
            if row["context"] is not None:
                png = z.read(row["context"] + ".png")
                codh.check(
                    sha256(png).hexdigest() == row["context"]
                    and len(read_context(png)) == row["cells"],
                    "Different pictured context",
                )
            yield row | dict(jpeg=jpeg, context_png=png)


def inputs(split):
    codh.check(split in ("dev", "test"), "Use train() for FIT")
    return _images(split)


def train():
    return _images("fit")


def verify_native(pin):
    """Authenticate both cohorts and byte addresses before touching either reference store."""
    native = PUBLIC.with_name("shuowen_context_reading")
    required = {"cost.json"} | {
        s + "." + name
        for s in ("dev", "test")
        for name in ("emissions.jsonl.gz", "pixels.zip")
    }
    required_bindings = [
        RECEIPT,
        codh.ROOT / "models/shuowen_context_reader/fit.json",
        PUBLIC.with_name("shuowen_context_assessment") / "reservation.json",
    ]
    old.verify_release(native / "freeze.json", pin, required, required_bindings)
    seen = set()
    for s in ("dev", "test"):
        ledger = old.read_jsonl(native / (s + ".emissions.jsonl.gz"))
        with ZipFile(native / (s + ".pixels.zip")) as archive:
            names = archive.namelist()
            available = set(names)
            codh.check(len(names) == len(available), "Duplicate native ZIP entry")
            for name in names:
                key, sep, ext = name.rpartition(".")
                codh.check(
                    sep
                    and ext in ("png", "jpg")
                    and key == codh.digest(archive.read(name)),
                    "Native image bytes differ",
                )
            for row, src in zip(ledger, _rows(s), strict=True):
                codh.check(
                    all(
                        row[k] == src[k]
                        for k in ("id", "group", "split", "source", "context")
                    )
                    and row["id"] not in seen
                    and row["source"] + ".jpg" in available
                    and (
                        row["context"] is None or row["context"] + ".png" in available
                    ),
                    "Incomplete joint native source release",
                )
                seen.add(row["id"])
                codh.check(
                    set(row["arms"])
                    == {"ordered", "bag", "image", "exchanged", "context"}
                    and "donor_id" in row,
                    "Missing comparison",
                )
                for arm in row["arms"].values():
                    codh.check(
                        all(k in arm for k in ("state", "gloss", "png", "stop"))
                        and (arm["png"] is None or arm["png"] + ".png" in available),
                        "Missing frozen arm",
                    )
    return True


def references(split, freeze_sha256):
    """Return historic Xu references with target-painter coverage after joint release verification."""
    codh.check(split in ("dev", "test"), "Unknown evaluation split")
    verify_native(freeze_sha256)
    rec = _receipt()
    path = PRIVATE / (split + ".references.jsonl.gz")
    codh.checked_file(path, rec["private"][path.name])
    from scripts.etym.shuowen_usage_reference_ink import attach_ink

    xu = {entry["id"]: entry for entry in codh.xu_entries()}
    originals = old.read_jsonl(path)
    for r, src in zip(originals, _rows(split), strict=True):
        codh.check(
            all(
                r[k] == src[k]
                for k in ("id", "group", "split", "ordinal", "source", "context")
            ),
            "Detached targets",
        )
        entry = xu[r["xu_id"]]
        codh.check(
            old.short_gloss(entry["text"]) == r["gloss"]
            and entry["radical"] == r["radical"],
            "Original Xu wording differs",
        )
        r.update(head=entry["char"], text=entry["text"], xu=entry)
    attach_ink(originals, rec)
    return iter(originals)
