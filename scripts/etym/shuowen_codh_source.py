"""Read and rebuild the complete CODH TE00039 crop index and its Shuowen links."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "references/evidence/shuowen_codh_source"
RECEIPT = PUBLIC / "preparation.json"
PROTOCOL = ROOT / "references/shuowen_codh_source_protocol.md"
ARCHIVE = ROOT / "artifacts/shuowen_codh_source/TE00039.zip"
ZIP_SHA = "d6226629d7b46613a0838a1c4b9866767433012bb01080d16d2e915c851e0ede"
XU = ROOT / "datasets/ilm_etym/zh/shuowen.jsonl.gz"
XU_SHA = "862a8878b3af0247e29403c21030c121582e738d875b759048ed5c8bfd2ba944"
PREPARATION_SHA = "bb1f75e66f813e444f5bdd25231608e96e5639184f6a20a59a2a1a7fd128f039"
PUBLISHER = "https://codh.rois.ac.jp/tensho/dataset/v2/TE00039.zip"
COORD = "TE00039/TE00039_coordinate.csv"
PAGES = "TE00039/TE00039_source.csv"
NOTES = "TE00039/TE00039_note.txt"
SOURCE_PINS = {
    COORD: "07469610ff7e3511847ebcc5d48356b6c83cb1da6a5d80d18635b4224b6beb7b",
    PAGES: "dfe06f7fb734996446f18c52be6a5190b74333c3d3d81107a1b5cd88eb9f3687",
    NOTES: "6a16c9cb289453f1baab4b48a71c521b02c535c33c194dbf32555f5788ed835b",
}


def dump(obj):
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def checked_file(path, expect):
    check(file_hash(path) == expect, f"Unexpected bytes for {path}")


def xu_entries():
    """The original local transcription in its native schema and publisher ID order."""
    checked_file(XU, XU_SHA)
    with gzip.open(XU, "rb") as raw:
        yield from map(json.loads, raw)


def sources():
    """All crop and linkage records in original coordinate-table order, without gloss text."""
    raw = RECEIPT.read_bytes()
    check(digest(raw) == PREPARATION_SHA, "Unexpected prepared source ledger")
    receipt = json.loads(raw)
    check(
        receipt["zip_sha256"] == ZIP_SHA and receipt["xu_sha256"] == XU_SHA,
        "Unexpected data edition",
    )
    path = PUBLIC / "sources.jsonl.gz"
    checked_file(path, receipt["files"][path.name])
    with gzip.open(path, "rb") as raw:
        yield from map(json.loads, raw)


@lru_cache(maxsize=1)
def _index(receipt_bytes):
    return {r["id"]: r["jpeg_sha256"] for r in sources()}


@lru_cache(maxsize=1)
def _check_archive(path, identity):
    checked_file(path, ZIP_SHA)


@contextmanager
def crop_archive():
    """Keep one authenticated ZIP open for a scan. The yielded callable takes a member ID."""
    index = _index(RECEIPT.read_bytes())
    stat = ARCHIVE.stat()
    _check_archive(
        ARCHIVE,
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
    )
    with ZipFile(ARCHIVE) as archive:

        def load(member):
            expected = index[member]
            data = archive.read(member)
            check(digest(data) == expected, "JPEG checksum mismatch")
            return data

        yield load


def jpeg(member):
    """The original publisher JPEG bytes, including its original encoding."""
    with crop_archive() as load:
        return load(member)


def table(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def candidate_sample(rows):
    order = sorted(
        rows,
        key=lambda r: (
            digest(("codh-shuowen-page-verification-v1|" + r["id"]).encode()),
            r["id"],
        ),
    )
    selected = []
    pages = set()
    heads = set()
    for r in order:
        if (
            r["tier"] == "primary_candidate"
            and r["head"] != "丕"
            and r["source_image"] not in pages
            and r["head"] not in heads
        ):
            selected.append(r["id"])
            pages.add(r["source_image"])
            heads.add(r["head"])
            if len(selected) == 24:
                break
    check(len(selected) == 24, "Too few sample candidates")
    return selected


def prepare(dest):
    from PIL import Image

    checked_file(ARCHIVE, ZIP_SHA)
    heads = defaultdict(list)
    variants = defaultdict(list)
    xu_by_id = {}
    for xu in xu_entries():
        check(xu["id"] not in xu_by_id, "Duplicate Xu entry ID")
        xu_by_id[xu["id"]] = xu
        heads[xu["char"]].append(xu["id"])
        for i, v in enumerate(xu.get("variants", [])):
            if v.get("char"):
                variants[v["char"]].append(dict(xu_id=xu["id"], variant_index=i))
    rows = []
    with ZipFile(ARCHIVE) as archive:
        names = archive.namelist()
        check(len(names) == len(set(names)), "Non-unique archive addresses")
        original = {n: archive.read(n) for n in SOURCE_PINS}
        for n, b in original.items():
            check(digest(b) == SOURCE_PINS[n], "Changed source table or notes: " + n)
        pages = table(original[PAGES])
        by_image = {p["Image"]: p for p in pages}
        check(len(pages) == len(by_image), "Duplicate source page ID")
        coordinates = table(original[COORD])
        counts = Counter(r["Unicode"] for r in coordinates)
        for row, r in enumerate(coordinates, 1):
            u = r["Unicode"]
            check(
                u.startswith("U+") and len(u.split("+")) == 2, "Unexpected Unicode code"
            )
            char = chr(int(u[2:], 16))
            image = r["Image"]
            x, y = int(r["X"]), int(r["Y"])
            declared = tuple(int(r[k]) if r[k] else None for k in ("Width", "Height"))
            member = f"TE00039/characters/{u}/{u}_{image}_X{x:04d}_Y{y:04d}.jpg"
            raw = archive.read(member)
            with Image.open(io.BytesIO(raw)) as im:
                check(
                    im.format == "JPEG"
                    and all(
                        v is None or v == measured
                        for v, measured in zip(declared, im.size)
                    ),
                    f"Geometry mismatch: {member}",
                )
                w, h = im.size
                pixels = digest(struct.pack(">II", w, h) + im.convert("RGB").tobytes())
            xu_ids = list(heads.get(char, []))
            variant_hits = variants.get(char, [])
            unique = (
                counts[u] == 1
                and len(xu_ids) == 1
                and char != "〓"
                and bool(xu_by_id[xu_ids[0]].get("text"))
            )
            cross = sorted({v["xu_id"] for v in variant_hits} - set(xu_ids))
            rows.append(
                dict(
                    id=member,
                    row=row,
                    member=member,
                    head_code=u,
                    head=char,
                    source_image=image,
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    geometry_recorded=all(v is not None for v in declared),
                    jpeg_sha256=digest(raw),
                    pixel_sha256=pixels,
                    jpeg_bytes=len(raw),
                    source_url=by_image[image]["Image Info"],
                    coordinate=r,
                    page=by_image[image],
                    xu_ids=xu_ids,
                    variant_matches=variant_hits,
                    cross_role_xu_ids=cross,
                    unique_primary_link=unique,
                    tier="primary_candidate" if unique and not cross else "catalog",
                )
            )
        jpeg_members = {n for n in names if n.lower().endswith(".jpg")}
        check(
            {r["id"] for r in rows} == jpeg_members and len(rows) == len(jpeg_members),
            "Coordinate and JPEG inventories differ",
        )
    report = {}
    for column in ("jpeg_sha256", "pixel_sha256"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[column]].append(r)
        for group in groups.values():
            different = len({r["head_code"] for r in group}) > 1
            for r in group:
                r[column + "_occurrences"] = len(group)
                r[column + "_head_conflict"] = different
        report[column] = dict(
            distinct=len(groups),
            duplicate_groups=sum(len(g) > 1 for g in groups.values()),
            occurrences_in_duplicate_groups=sum(
                len(g) for g in groups.values() if len(g) > 1
            ),
            conflicting_head_groups=sum(
                len({r["head_code"] for r in g}) > 1 for g in groups.values()
            ),
        )
    dest.mkdir(parents=True, exist_ok=True)
    ledger = dest / "sources.jsonl.gz"
    with ledger.open("wb") as f, gzip.GzipFile(
        filename="", mode="wb", fileobj=f, mtime=0
    ) as compressed:
        for r in rows:
            compressed.write(dump(r) + b"\n")
    sample = dest / "review_ids.json"
    sample.write_bytes(dump(candidate_sample(rows)) + b"\n")
    result = dict(
        zip_sha256=ZIP_SHA,
        zip_bytes=ARCHIVE.stat().st_size,
        zip_url=PUBLISHER,
        publication="Seal Character Dataset, book TE00039, Kyoto University Institute for Research in Humanities, Eastern Classics Digital Library. NIJL collection, processing by CODH and DHII.",
        license="CC BY-SA 4.0",
        collection_doi="10.20676/00000390",
        edition="Xu Shen, revised by Xu Xuan and others. Panyu Chen Changzhi 1873 edition. 說文解字十五卷 坿 通檢十四卷末一卷.",
        note_members=SOURCE_PINS,
        xu_sha256=XU_SHA,
        xu_source="shuowen.org, Apache-2.0 transcription. Historical text public domain.",
        pixel_hash="SHA256 of big-endian uint32 width and height followed by row-major decoded RGB bytes without resizing or EXIF rotation.",
        protocol_sha256=file_hash(PROTOCOL),
        files={p.name: file_hash(p) for p in (ledger, sample)},
        rows=len(rows),
        rows_with_missing_recorded_size=[
            r["id"] for r in rows if not r["geometry_recorded"]
        ],
        head_codes=len(counts),
        source_images=len({r["source_image"] for r in rows}),
        pages_in_source_csv=len(pages),
        transcription_entries=len(xu_by_id),
        tiers=dict(Counter(r["tier"] for r in rows)),
        unique_primary_links=sum(r["unique_primary_link"] for r in rows),
        literal_primary_entry_counts=dict(Counter(len(r["xu_ids"]) for r in rows)),
        rows_with_explicit_variant_match=sum(bool(r["variant_matches"]) for r in rows),
        rows_with_conflicting_variant_role=sum(
            bool(r["xu_ids"]) and bool(r["cross_role_xu_ids"]) for r in rows
        ),
        content_duplicates=report,
    )
    (dest / "preparation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PUBLIC)
    args = parser.parse_args()
    prepare(args.output)
