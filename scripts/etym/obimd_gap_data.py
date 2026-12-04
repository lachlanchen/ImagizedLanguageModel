"""Source-only masked OBIMD inputs, full TRAIN sequences and separately sealed references."""

from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "references/evidence/obimd_gap_data"
PRIVATE = ROOT / "artifacts/obimd_gap_data"
RECEIPT = PUBLIC / "preparation.json"
PROTOCOL = ROOT / "references/obimd_gap_data_protocol.md"
PROTOCOL_SHA = "11935792364a4b5edf7685c57ac7b9b358a4ea6464a63677d48fbedf4434bba4"
SPLITS = ("train", "dev", "test")
ZERO = bytes(512)


def digest(raw):
    return sha256(raw).hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for raw in iter(lambda: f.read(1 << 20), b""):
            h.update(raw)
    return h.hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_json(path):
    return json.loads(path.read_bytes())


def compact(obj):
    return json.dumps(
        obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def rows(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


def receipt():
    info = read_json(RECEIPT)
    require(
        info["protocol_sha256"] == PROTOCOL_SHA == file_hash(PROTOCOL)
        and file_hash(Path(__file__)) == info["api_sha256"],
        "Unexpected data implementation or protocol",
    )
    return info


def checked(root, name, info):
    path = root / name
    require(file_hash(path) == info["files"][name], "Changed data file " + name)
    return path


def _split(split):
    require(split in SPLITS, "Unknown split")
    return split


def pixels(cells, mask_start=None):
    if mask_start is not None:
        require(
            0 < mask_start and mask_start + 2 < len(cells), "Mask must have two flanks"
        )
    page = np.full((64, 64 * len(cells)), 255, np.uint8)
    require(len(cells) > 0, "Empty cell strip")
    for j, cell in enumerate(cells):
        slot = page[:, j * 64 : (j + 1) * 64]
        if mask_start is not None and j in (mask_start, mask_start + 1):
            slot[:] = 127
        elif cell is not None:
            require(len(cell) == 512 and cell != ZERO, "Bad native ink")
            slot[:] = (
                255
                - np.unpackbits(np.frombuffer(cell, np.uint8), bitorder="big").reshape(
                    64, 64
                )
                * 255
            )
    output = BytesIO()
    Image.fromarray(page).save(output, format="PNG", compress_level=6)
    return output.getvalue()


def decode(png):
    """Decode visible packed ink. A missing crop and a hole both return None, with holes located by start."""
    with Image.open(BytesIO(png)) as im:
        require(
            im.format == "PNG"
            and im.mode == "L"
            and im.height == 64
            and im.width % 64 == 0,
            "Invalid native inscription strip",
        )
        a = np.asarray(im)
    cells = []
    holes = []
    for i in range(a.shape[1] // 64):
        part = a[:, i * 64 : (i + 1) * 64]
        if (part == 127).all():
            holes.append(i)
            cells.append(None)
        else:
            require(((part == 0) | (part == 255)).all(), "Unknown grayscale code")
            b = np.packbits(part == 0, bitorder="big").tobytes()
            cells.append(b if b != ZERO else None)
    require(
        len(holes) == 2
        and holes[1] == holes[0] + 1
        and holes[0] > 0
        and holes[1] + 1 < len(cells)
        and cells[holes[0] - 1]
        and cells[holes[1] + 1],
        "Expected two interior holes with pictured neighbors",
    )
    return tuple(cells), holes[0]


def reply(bits):
    """Render exactly two nonempty native crops in packed-bit order."""
    require(len(bits) == 2 and all(bits), "Expected a pair of native crops")
    return pixels(bits)


def bank(path):
    result = {}
    with gzip.open(path, "rb") as f:
        for bits in iter(lambda: f.read(512), b""):
            require(len(bits) == 512 and bits != ZERO, "Bad packed crop")
            key = digest(bits)
            require(key not in result, "Duplicate crop in bank")
            result[key] = bits
    return result


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    piece: str
    group: int
    component: str
    positions: int
    mask_start: int
    png: bytes
    line: int

    @property
    def length(self):
        return self.positions


@dataclass(frozen=True, slots=True)
class TrainGroup:
    id: str
    piece: str
    group: int
    component: str
    labels: tuple
    readings: tuple
    bits: tuple
    mask_start: int
    line: int


@dataclass(frozen=True, slots=True)
class Ref:
    id: str
    mask_start: int
    labels: tuple
    targets: tuple
    readings: tuple
    target_bits: tuple
    glyph_ids: tuple
    parquet_rows: tuple


def _visible(split, info):
    return bank(checked(PUBLIC, _split(split) + ".visible.bits.gz", info))


def _source(r, crops):
    k = r["mask_start"]
    ix = r["cells"]
    require(
        len(ix) == r["positions"] and ix[k : k + 2] == [None, None],
        "Hidden address in source",
    )
    p = pixels(tuple(crops[v] if v else None for v in ix), k)
    require(digest(p) == r["png_sha256"], "Wrong source PNG")
    return Source(
        r["id"], r["piece"], r["group"], r["component"], len(ix), k, p, r["line"]
    )


def inputs(split="dev"):
    info = receipt()
    crops = _visible(split, info)
    for r in rows(checked(PUBLIC, split + ".sources.jsonl.gz", info)):
        yield _source(r, crops)


def train_sequences():
    info = receipt()
    crops = _visible("train", info)
    crops.update(bank(checked(PUBLIC, "train.extra.bits.gz", info)))
    for r in rows(checked(PUBLIC, "train.labels.jsonl.gz", info)):
        yield TrainGroup(
            r["id"],
            r["piece"],
            r["group"],
            r["component"],
            tuple(r["labels"]),
            tuple(r["readings"]),
            tuple(crops[k] if k else None for k in r["cells"]),
            r["mask_start"],
            r["line"],
        )


def train():
    for s, r in zip(inputs("train"), train_sequences(), strict=True):
        require(s.id == r.id and s.mask_start == r.mask_start, "TRAIN join differs")
        yield s, r.labels[r.mask_start : r.mask_start + 2]


def exemplar_catalog():
    info = receipt()
    return read_json(checked(PUBLIC, "train.exemplars.json", info))


def exemplars():
    info = receipt()
    available = _visible("train", info)
    available.update(bank(checked(PUBLIC, "train.extra.bits.gz", info)))
    return {
        label: available[r["bits_sha256"]] for label, r in exemplar_catalog().items()
    }


def _values(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _values(value)
    elif isinstance(obj, list):
        for v in obj:
            yield from _values(v)
    elif isinstance(obj, str):
        yield obj


def references(split, *, freeze_path, freeze_sha256):
    require(split in ("dev", "test"), "Use train_sequences for TRAIN")
    freeze_path = Path(freeze_path)
    require(file_hash(freeze_path) == freeze_sha256, "Wrong external output freeze")
    info = receipt()
    pins = set(_values(read_json(freeze_path)))
    require(
        file_hash(RECEIPT) in pins
        or {info["files"][split + s] for s in (".sources.jsonl.gz", ".visible.bits.gz")}
        <= pins,
        "Freeze does not bind the cohort",
    )
    crops = _visible(split, info)
    crops.update(bank(checked(PRIVATE, split + ".extra.bits.gz", info)))
    for r in rows(checked(PRIVATE, split + ".labels.jsonl.gz", info)):
        k = r["mask_start"]
        yield Ref(
            r["id"],
            k,
            tuple(r["labels"]),
            tuple(r["labels"][k : k + 2]),
            tuple(r["readings"][k : k + 2]),
            tuple(crops[h] for h in r["cells"][k : k + 2]),
            tuple(r["glyph_ids"][k : k + 2]),
            tuple(r["parquet_rows"][k : k + 2]),
        )
