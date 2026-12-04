"""Verified original pictured head and attested four-row page for each new family."""

from zipfile import ZipFile

from scripts.etym import affix_definition_data as data

PUBLIC = data.PUBLIC.with_name("masked_count_definition_data")
PRIVATE = data.PRIVATE.with_name("masked_count_definition_data")
SOURCES = PUBLIC / "sources.json"
SOURCES_SHA256 = "3979222cb310f16dda86ef182960a04246f830b8a6947c1c38759e8661658f1f"


def manifest():
    return data.read(SOURCES, SOURCES_SHA256)


def inputs(split):
    """Yield all 24 source records in ordinal order, with the attested page in png."""
    data.check(split in data.SPLITS, "Expected dev or test")
    receipt = manifest()
    path = PUBLIC / "pixels.zip"
    data.check(
        data.sha(path) == receipt["pixels_sha256"], "Source image archive changed"
    )
    with ZipFile(path) as z:
        for case in receipt["cases"]:
            if case["split"] != split:
                continue
            page = z.read(case["source"] + ".png")
            head = z.read(case["head_png"] + ".png")
            data.check(
                data.digest(page) == case["source"]
                and data.digest(head) == case["head_png"],
                "Incorrect page or head crop",
            )
            yield case | {"png": page}


def references(split, freeze_sha256):
    """Yield the separately sealed senses after the terminal three-arm release."""
    from scripts.etym.masked_count_definition_references import references as verified

    yield from verified(split, freeze_sha256)
