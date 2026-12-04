"""Fold-isolated native TLA lines, annotation-bearing FIT words and sealed held references."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.etym.tla_translation_data import (
    ROOT,
    file_hash,
    pack,
    read,
    words,
)

PUBLIC = ROOT / "references/evidence/tla_word_reading_data"
PRIVATE = ROOT / "artifacts/tla_word_reading_data"
PROTOCOL = ROOT / "references/tla_word_reading_data_protocol.md"
RECEIPT = PUBLIC / "preparation.json"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def H(raw):
    return sha256(raw).hexdigest()


def _receipt():
    info = json.loads(RECEIPT.read_bytes())
    check(
        info["api_sha256"] == file_hash(__file__)
        and info["protocol_sha256"] == file_hash(PROTOCOL),
        "Word-reader ABI or registration changed",
    )
    return info


def checked(name, *, private=False):
    path = (PRIVATE if private else PUBLIC) / name
    check(file_hash(path) == _receipt()["files"][name], "Changed projection " + name)
    return path


def records(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


@dataclass(frozen=True, slots=True)
class Focal:
    id: str
    position: int
    word: int
    start: int
    end: int
    keys: tuple
    form_sha256: str
    png: bytes


@dataclass(frozen=True, slots=True)
class TrainWord(Focal):
    lemma_id: str
    lemma_form: str
    transliteration: str
    upos: str
    grammatical_gloss: str


@dataclass(frozen=True, slots=True)
class SourceLine:
    id: str
    component: str
    source: tuple
    png: bytes
    words: tuple
    source_sha256: str
    png_sha256: str

    @property
    def keys(self):
        return self.source


@dataclass(frozen=True, slots=True)
class TrainLine(SourceLine):
    pass


def train_palette():
    available = {}
    with gzip.open(checked("fit.ink.gz"), "rb") as f:
        for raw in iter(lambda: f.read(1024), b""):
            key = H(raw)
            check(len(raw) == 1024 and key not in available, "Invalid FIT tile bank")
            available[key] = raw
    return available


def dictionary():
    """Licensed metadata keyed only by inner-FIT output lemma IDs."""
    with gzip.open(checked("fit.dictionary.json.gz"), "rb") as f:
        return json.load(f)


def lookup(lemma_id, entries):
    return entries.get(
        lemma_id,
        {
            "status": "missing",
            "reason": "outside_fit_id_inventory",
            "edition": None,
            "wording": [],
            "entries": {},
        },
    )


LABELS = ("lemma_id", "lemma_form", "transliteration", "upos", "grammatical_gloss")


def _line(r, seq, png, annotations, cache):
    check(
        H(png) == r["png_sha256"] and read(png) == seq,
        "Line PNG or reader layout changed",
    )
    labelled = annotations is not None
    focals = []
    with Image.open(BytesIO(png)) as im:
        for n, span in enumerate(r["words"]):
            w = seq[span["word"]]
            h = span["form_sha256"]
            check(
                span["position"] == n and 0 < len(w) == span["end"] - span["start"],
                "Wrong focal span",
            )
            if h not in cache:
                chip = im.crop((32 * span["start"], 0, 32 * span["end"], 32))
                buf = BytesIO()
                chip.save(buf, format="PNG")
                b = buf.getvalue()
                check(read(b) == (w,), "Focal PNG differs from visible address")
                cache[h] = b
            vals = dict(
                id=span["id"],
                position=n,
                word=span["word"],
                start=span["start"],
                end=span["end"],
                keys=w,
                form_sha256=h,
                png=cache[h],
            )
            if labelled:
                a = annotations[n]
                check(a["id"] == span["id"], "Annotation address changed")
                focals.append(TrainWord(**vals, **{k: a[k] for k in LABELS}))
            else:
                focals.append(Focal(**vals))
    return (TrainLine if labelled else SourceLine)(
        r["id"],
        r["component"],
        seq,
        png,
        tuple(focals),
        r["source_sha256"],
        r["png_sha256"],
    )


def train():
    bank = train_palette()
    cache = {}
    for r in records(checked("fit.jsonl.gz")):
        seq = words(r["source"])
        yield _line(r, seq, pack(seq, bank), r["labels"], cache)


train_lines = train


def _held(annotations=None):
    cache = {}
    with ZipFile(checked("held.sources.zip")) as archive:
        for r in records(checked("held.sources.jsonl.gz")):
            labels = None
            if annotations is not None:
                a = next(annotations)
                check(a["id"] == r["id"], "Wrong held annotation line")
                labels = a["labels"]
            yield _line(
                r,
                words(r["source"]),
                archive.read(r["png_sha256"] + ".png"),
                labels,
                cache,
            )
    if annotations is not None:
        check(next(annotations, None) is None, "Trailing annotations")


def inputs():
    yield from _held()


def references(*, freeze_path, freeze_sha256):
    """Open private held labels only after verifying the caller's externally sealed joint native emissions."""
    path = Path(freeze_path)
    check(file_hash(path) == freeze_sha256, "Wrong external word-reader freeze")
    seal = json.loads(path.read_bytes())
    pins = set(seal["bindings"].values())
    check(
        {file_hash(RECEIPT), _receipt()["reservation_sha256"]} <= pins,
        "Unbound data or reservation",
    )
    for name in ("emissions.jsonl.gz", "pixels.zip"):
        check(
            file_hash(path.parent / name) == seal["files"][name],
            "Incomplete joint emissions",
        )
    yield from _held(iter(records(checked("held.labels.jsonl.gz", private=True))))
