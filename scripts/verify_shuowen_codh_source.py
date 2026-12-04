"""Replay the CODH crop, Xu transcription and fixed-page source checks."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from struct import pack
import tarfile
from zipfile import ZipFile

from PIL import Image, ImageStat

from scripts.etym import shuowen_codh_source as data


def require(condition, address):
    if not condition:
        raise ValueError(f"Failed verification at {address}")


def sha(content):
    return sha256(content).hexdigest()


def check_crops(rows):
    with ZipFile(data.ARCHIVE) as archive, data.crop_archive() as load:
        require(archive.testzip() is None, "publisher ZIP CRC")
        names = {name for name in archive.namelist() if name.endswith(".jpg")}
        require(
            names == {r["id"] for r in rows} and len(names) == len(rows),
            "all JPEG members",
        )
        raw = archive.read(data.COORD).decode("utf-8-sig")
        records = list(csv.DictReader(StringIO(raw)))
        require(len(records) == len(rows), "coordinate inventory length")
        source_raw = archive.read(data.PAGES).decode("utf-8-sig")
        pages = {r["Image"]: r for r in csv.DictReader(StringIO(source_raw))}
        encoded, decoded = set(), set()
        for i, (r, coordinate) in enumerate(zip(rows, records), 1):
            member = r["id"]
            image_id, ucode = coordinate["Image"], coordinate["Unicode"]
            x, y = int(coordinate["X"]), int(coordinate["Y"])
            require(
                member
                == f"TE00039/characters/{ucode}/{ucode}_{image_id}_X{x:04}_Y{y:04}.jpg",
                member,
            )
            require(
                r["head"] == chr(int(ucode[2:], 16)) and r["head_code"] == ucode, member
            )
            require(
                r["row"] == i
                and r["coordinate"] == coordinate
                and r["page"] == pages[image_id],
                member,
            )
            raw = load(member)
            require(
                raw == archive.read(member) and sha(raw) == r["jpeg_sha256"], member
            )
            with Image.open(BytesIO(raw)) as im:
                physical = sha(pack(">II", *im.size) + im.convert("RGB").tobytes())
                require(
                    im.size == (r["width"], r["height"])
                    and physical == r["pixel_sha256"],
                    member,
                )
                for dimension, actual in zip(("Width", "Height"), im.size):
                    if coordinate[dimension]:
                        require(int(coordinate[dimension]) == actual, member)
            encoded.add(r["jpeg_sha256"])
            decoded.add(physical)
    return {
        "jpeg_members": len(rows),
        "coordinate_rows": len(records),
        "pages": len(pages),
        "unique_jpeg": len(encoded),
        "unique_decoded": len(decoded),
    }


def check_xu(path):
    sha_expected = "5e889134c91ffc7881af01202a975ae26cf26cf69befd5cc171cfcf82aa4011c"
    require(data.file_hash(path) == sha_expected, "transcription source archive")
    rows = {r["id"]: r for r in data.xu_entries()}
    seen = set()
    fields = {
        "wordhead": "char",
        "volume": "volume",
        "radical": "radical",
        "pronunciation": "fanqie",
        "pinyin_full": "pinyin",
        "xuan_note": "xu_xuan_note",
        "kai_note": "xu_kai_note",
    }
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            match = re.fullmatch(r"[^/]+/data/(\d+)\.json", member.name)
            if not match or not member.isfile():
                continue
            original = json.load(archive.extractfile(member))
            key = original["id"]
            require(key == int(match[1]) and key not in seen, member.name)
            row = rows[key]
            seen.add(key)
            require(
                all(
                    (
                        original.get(k)
                        if k in ("wordhead", "volume", "radical")
                        else (original.get(k) or None)
                    )
                    == row.get(dest)
                    for k, dest in fields.items()
                ),
                member.name,
            )
            require((original.get("explanation") or "") == row["text"], member.name)
            variants = [
                {"char": v.get("wordhead"), "text": v.get("explanation")}
                for v in original.get("variants") or []
            ]
            require(variants == row.get("variants", []), member.name)
    require(seen == set(rows), "transcription ID inventory")
    return {
        "repository_commit": "6553a350763ce4feca2c5d1cc2cad7e594dc2975",
        "tar_sha256": sha_expected,
        "upstream_entries": len(seen),
        "local_fields_replayed": list(fields.values()) + ["text", "variants"],
    }


def check_pages(root, rows):
    raw = (data.PUBLIC / "page_audit.json").read_bytes()
    audit = json.loads(raw)
    require(audit["preparation_sha256"] == data.PREPARATION_SHA, "crop preparation")
    sample = (data.PUBLIC / "review_ids.json").read_bytes()
    require(
        sha(sample) == audit["sample_sha256"]
        and json.loads(sample) == [r["id"] for r in audit["cases"]],
        "fixed sample",
    )
    index = {r["id"]: r for r in rows}
    scores = []
    with data.crop_archive() as load:
        for case in audit["cases"]:
            r = index[case["id"]]
            require(
                r["jpeg_sha256"] == case["jpeg_sha256"]
                and r["source_url"] == case["source_url"],
                r["id"],
            )
            page = (root / (r["source_image"] + ".jpg")).read_bytes()
            require(sha(page) == case["page_sha256"], r["source_image"])
            x, y, w, h = case["matched_xywh"]
            with Image.open(BytesIO(page)) as im, Image.open(
                BytesIO(load(r["id"]))
            ) as original:
                require(list(im.size) == case["page_size"], r["source_image"])
                a = im.convert("L").crop((x, y, x + w, y + h))
                b = original.convert("L").resize((w, h), Image.Resampling.BOX)
                mean_a, mean_b = ImageStat.Stat(a).mean[0], ImageStat.Stat(b).mean[0]
                sd_a, sd_b = ImageStat.Stat(a).stddev[0], ImageStat.Stat(b).stddev[0]
                cov = sum(
                    (v - mean_a) * (u - mean_b)
                    for v, u in zip(a.tobytes(), b.tobytes())
                ) / (w * h)
                scores.append(cov / (sd_a * sd_b))
    return {
        "page_audit_sha256": sha(raw),
        "original_pages_verified": len(scores),
        "min_fixed_rect_pearson_box_resize": round(min(scores), 5),
        "mean_fixed_rect_pearson_box_resize": round(sum(scores) / len(scores), 5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xu-archive", type=Path, required=True)
    parser.add_argument("--page-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = list(data.sources())
    result = {
        "preparation_sha256": data.PREPARATION_SHA,
        "crops": check_crops(rows),
        "transcription": check_xu(args.xu_archive),
        "pages": check_pages(args.page_dir, rows),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
