"""Read separate fit pairs, source-only query PNGs and post-freeze translation references."""

from dataclasses import dataclass
import gzip
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.etym import cache_bilingual_sentence_targets as cache

corpus = cache.corpus
native = corpus.data.native
H = native.hashfile
require = corpus.require
PUBLIC = corpus.ROOT / "references/evidence/visual_translation_partition"
PRIVATE = corpus.ROOT / "artifacts/visual_translation_partition"
RECEIPT = PUBLIC / "partition.json"
PROTOCOL = corpus.ROOT / "references/visual_translation_partition_protocol.md"
PROTOCOL_SHA = "bb3d3ac05c976d576d7b782f7e82a01a9ae64757c50480cef275ce670ce6e422"
CACHE_SHA = "8caa533ad8d76f48749162df4f38aa7c94955f8b3133367920169cfed3bf3123"


@dataclass(slots=True, frozen=True)
class FitRow:
    id: str
    domain: str
    component: str
    zh: tuple[str, ...]
    en: tuple[str, ...]
    weight: float
    teacher_index: int


@dataclass(slots=True, frozen=True)
class Source:
    id: str
    domain: str
    component: str
    png: bytes


@dataclass(slots=True, frozen=True)
class Ref:
    id: str
    source_text: str
    translations: tuple[str, ...]
    target_keys: tuple[tuple[str, ...], ...]
    original_ids: tuple[str, ...]
    credits: tuple[str, ...]
    teacher_indices: tuple[int, ...]


def _receipt():
    info = json.loads(RECEIPT.read_bytes())
    require(
        info["protocol_sha256"] == PROTOCOL_SHA
        and info["translation_cache_sha256"] == CACHE_SHA
        and info["api_sha256"] == H(Path(__file__)),
        "Partition release differs",
    )
    return info


def _checked(path, info):
    require(H(path) == info["files"][path.name], "Changed partition file " + path.name)
    return path


def palette():
    """Return exactly the ink tiles present on either side of a fit row."""
    bank = {}
    with gzip.open(_checked(PRIVATE / "fit.tiles.gz", _receipt()), "rb") as f:
        for raw in iter(lambda: f.read(1024), b""):
            require(len(raw) == 1024, "Partial ink tile")
            bank[corpus.digest(raw)] = raw
    return bank


def png(keys, palette):
    """Render an unpadded 32-pixel-high, grayscale native strip."""
    buf = BytesIO()
    corpus.data.strip(keys, palette).save(buf, format="PNG")
    return buf.getvalue()


def train():
    """Yield original fit rows in frozen order without opening reserved pairs or texts."""
    info = _receipt()
    keys = sorted(palette())
    for r in native.read_rows(_checked(PRIVATE / "fit.jsonl.gz", info)):
        yield FitRow(
            r["id"],
            r["domain"],
            r["component"],
            tuple(keys[i] for i in r["zh"]),
            tuple(keys[i] for i in r["en"]),
            r["weight"],
            r["teacher_index"],
        )


class _FitTargets:
    def __init__(self):
        self.indices = {
            r["id"]: r["teacher_index"]
            for r in native.read_rows(_checked(PUBLIC / "fit.ids.jsonl.gz", _receipt()))
        }
        self.home = cache.DEFAULT / "translation"
        path = self.home / "complete.json"
        require(H(path) == CACHE_SHA, "Wrong translation cache seal")
        self.complete = json.loads(path.read_bytes())
        self.shards = {}

    def __getitem__(self, row_id):
        index = self.indices[row_id]
        start = index // cache.SHARD * cache.SHARD
        if start not in self.shards:
            name = f"{start:07d}"
            path = self.home / "shards" / name
            require(
                H(path / "receipt.json") == self.complete["shard_receipts"][name],
                "Translation shard seal changed",
            )
            receipt = json.loads((path / "receipt.json").read_bytes())
            require(
                receipt["binding_sha256"] == self.complete["binding_sha256"]
                and H(path / "vectors.npy") == receipt["array_sha256"],
                "Translation vector array changed",
            )
            self.shards[start] = np.load(
                path / "vectors.npy", mmap_mode="r", allow_pickle=False
            )
        return self.shards[start][index - start].copy()


def fit_targets():
    """Look up a private copy of the sealed unit vector for an admitted fit row ID."""
    return _FitTargets()


def inputs():
    """Yield source PNGs in selection order; only public source-side files are opened."""
    info = _receipt()
    roster = _checked(PUBLIC / "sources.jsonl", info)
    with roster.open("rb") as rows, ZipFile(
        _checked(PUBLIC / "sources.zip", info)
    ) as z:
        for row in map(json.loads, rows):
            raw = z.read(row["member"])
            require(corpus.digest(raw) == row["png_sha256"], "Wrong Chinese source PNG")
            yield Source(row["id"], row["domain"], row["component"], raw)


def references(*, freeze_path, freeze_sha256):
    """For the assessor after authenticating the joint emission freeze and its complete scope."""
    require(H(Path(freeze_path)) == freeze_sha256, "Emission freeze SHA-256 differs")
    for r in native.read_rows(_checked(PRIVATE / "references.jsonl.gz", _receipt())):
        yield Ref(
            r["id"],
            r["source_text"],
            tuple(r["translations"]),
            tuple(tuple(keys) for keys in r["target_keys"]),
            tuple(r["original_ids"]),
            tuple(r["credits"]),
            tuple(r["teacher_indices"]),
        )
