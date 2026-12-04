"""Index all original top-level objects and ordered partOf links without decoding sentence contents."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.audit_tla_document_schema import ARCHIVE_SHA, tag

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "references/evidence/tla_document_schema"
NAME = "hierarchy.jsonl.gz"
RECEIPT = "hierarchy.json"


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def build(archive, directory):
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Incorrect source archive")
    reference = json.loads((PUBLIC / "recount.json").read_bytes())
    seen = set()
    count = 0
    missing = []
    all_parents = set()
    tmp = directory / (NAME + ".tmp")
    with ZipFile(archive) as z, tmp.open("xb") as stream, gzip.GzipFile(
        fileobj=stream, mode="wb", filename="", mtime=0
    ) as out:
        if set(z.namelist()) != set(reference["members"]):
            raise ValueError("Archive members differ")
        for member in z.namelist():
            raw = z.read(member)
            if sha256(raw).hexdigest() != reference["members"][member]["sha256"]:
                raise ValueError(member)
            for i, obj in enumerate(json.loads(raw)):
                key = obj["_id"]
                if key in seen:
                    raise ValueError(f"Duplicate top-level ID {key}")
                seen.add(key)
                parents = [
                    relation.get("objectId")
                    for relation in obj.get("relations", [])
                    if relation.get("type") == "partOf"
                ]
                if any(not isinstance(p, str) or not p for p in parents):
                    missing.append([member, i, key])
                all_parents.update(p for p in parents if isinstance(p, str))
                row = {
                    "id": key,
                    "class": tag(obj),
                    "type": obj.get("type"),
                    "parents": parents,
                    "member": member,
                }
                out.write(
                    json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode()
                    + b"\n"
                )
                count += 1
    tmp.replace(directory / NAME)
    metadata = dict(
        archive_sha256=ARCHIVE_SHA,
        recount_sha256=digest(PUBLIC / "recount.json"),
        records=count,
        partOf_without_id=missing,
        unresolved_distinct_parent_ids=len(all_parents - seen),
        files={NAME: digest(directory / NAME)},
    )
    (directory / RECEIPT).write_text(json.dumps(metadata, indent=2) + "\n")


def load(directory=PUBLIC):
    """Return {original ID: record}; parents preserve order, duplicates and unresolved IDs."""
    directory = Path(directory)
    receipt = json.loads((directory / RECEIPT).read_bytes())
    if (
        receipt["archive_sha256"] != ARCHIVE_SHA
        or digest(directory / NAME) != receipt["files"][NAME]
    ):
        raise ValueError("Incorrect hierarchy payload")
    with gzip.open(directory / NAME, "rt", encoding="utf-8") as f:
        rows = {r["id"]: r for r in map(json.loads, f)}
    if len(rows) != receipt["records"]:
        raise ValueError("Hierarchy ID count disagrees")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if (PUBLIC / RECEIPT).exists():
        raise FileExistsError(PUBLIC / RECEIPT)
    build(args.archive, PUBLIC)
    print(len(load()), digest(PUBLIC / NAME))
