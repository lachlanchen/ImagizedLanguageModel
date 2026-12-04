"""Public source addresses and private original grayscale strips."""

from functools import lru_cache
from pathlib import Path
import re
from zipfile import ZipFile

from scripts.etym import affix_definition_data as data

PUBLIC = data.PUBLIC.with_name("printed_derivative_heads")
PRIVATE = data.PRIVATE.with_name("printed_derivative_heads")
RECEIPT = PUBLIC / "preparation.json"
PREPARATION_SHA256 = "888552b0bc18bea82e31a6bf4a02c625ce725de1eb76a8ea16d2cfa5b8db4e43"
BOOKS = ("jin-root", "jin-affix", "ayto")


def manifest():
    return data.read(RECEIPT, PREPARATION_SHA256)


def inputs(split):
    """Yield every original request in release order, including unavailable books."""
    if split not in data.SPLITS:
        raise ValueError("Expected dev or test")
    name = split + ".sources.jsonl.gz"
    yield from data.records(PUBLIC / name, manifest()["files"][name])


@lru_cache(maxsize=1)
def _archive_verified(path: Path, size, mtime_ns, ctime_ns, inode, pin):
    data.check(data.sha(path) == pin, "Private crop archive changed")


def png(sha):
    """Read a member of the authenticated private book archive by PNG digest."""
    if not isinstance(sha, str) or re.fullmatch("[0-9a-f]{64}", sha) is None:
        raise ValueError("Expected a lowercase SHA-256")
    path = PRIVATE / "pixels.zip"
    stat = path.stat()
    _archive_verified(
        path,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        stat.st_ino,
        manifest()["private_pixels_sha256"],
    )
    with ZipFile(path) as z:
        raw = z.read(sha + ".png")
    data.check(data.digest(raw) == sha, "Wrong private crop bytes")
    return raw
