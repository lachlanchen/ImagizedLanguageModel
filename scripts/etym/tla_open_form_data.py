"""Native source-only Egyptian word enrollment and post-freeze edition references."""

from contextlib import ExitStack
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.etym import tla_translation_data as native
from scripts.etym import tla_word_reading_data as previous
from scripts.etym import tla_phrase_translation_data as phrase
from scripts.etym.prepare_tla_translation import original

ROOT = native.ROOT
PUBLIC = ROOT / "references/evidence/tla_open_form_data"
RECEIPT = PUBLIC / "preparation.json"
PROTOCOL = ROOT / "references/tla_open_form_data_protocol.md"
RESERVATION = ROOT / "references/evidence/tla_open_form_assessment/reservation.json"
FIT = ROOT / "models/tla_open_spelling_reader/fit.json"
FREEZE = ROOT / "references/evidence/tla_open_form_reading/freeze.json"
SPLITS = ("dev", "test")
ARMS = {"backoff", "nearest", "bag", "context_only", "frequency", "original"}
FIELDS = ("transliteration", "lemmatization", "UPOS", "glossing")

train = previous.train
train_palette = previous.train_palette
dictionary = previous.dictionary


@dataclass(frozen=True, slots=True)
class Word(previous.Focal):
    oov: bool
    unseen_sign_cells: int


@dataclass(frozen=True, slots=True)
class SourceLine(previous.SourceLine):
    corpus: str
    row: int


def chip(png_image, start, end):
    buf = BytesIO()
    png_image.crop((start * 32, 0, end * 32, 32)).save(buf, format="PNG")
    return buf.getvalue()


def roster(split):
    native.check(split in SPLITS, "Unknown split")
    seal = json.loads(RECEIPT.read_bytes())
    name = split + ".sources.jsonl.gz"
    native.check(
        native.file_hash(PUBLIC / name) == seal["files"][name], "Source roster digest"
    )
    yield from native.records(PUBLIC / name)


def inputs(split):
    for row, old in zip(roster(split), phrase.inputs(split), strict=True):
        native.check(
            (row["id"], row["component"], row["corpus"], row["row"], row["png_sha256"])
            == (old.id, old.component, old.corpus, old.row, native.H(old.png)),
            "Reserved source address mismatch",
        )
        seq = native.read(old.png)
        native.check(
            seq == old.source and native.H(native.dump(seq)) == row["source_sha256"],
            "Native source digest",
        )
        words = []
        with Image.open(BytesIO(old.png)) as im:
            for span in row["words"]:
                keys = seq[span["word"]]
                png = chip(im, span["start"], span["end"])
                native.check(
                    native.H(native.dump(keys)) == span["form_sha256"]
                    and native.read(png) == (keys,)
                    and native.H(png) == span["focal_png"],
                    "Native word crop",
                )
                words.append(
                    Word(
                        **{k: v for k, v in span.items() if k != "focal_png"},
                        keys=keys,
                        png=png,
                    )
                )
        yield SourceLine(
            old.id,
            old.component,
            seq,
            old.png,
            tuple(words),
            row["source_sha256"],
            row["png_sha256"],
            old.corpus,
            old.row,
        )


def check_files(seal_path, seal, required):
    for name in required:
        native.check(name in seal["files"], "Incomplete two-split freeze")
    for name, sha in seal["files"].items():
        p = (seal_path.parent / name).resolve()
        native.check(
            p.is_relative_to(seal_path.parent) and native.file_hash(p) == sha,
            "Invalid frozen file " + name,
        )


def authenticate(freeze_path, freeze_sha256):
    p = Path(freeze_path).resolve()
    native.check(
        p == FREEZE.resolve() and native.file_hash(p) == freeze_sha256,
        "External open-form freeze",
    )
    seal = json.loads(p.read_bytes())
    for required in (RECEIPT, RESERVATION, FIT):
        native.check(
            seal["bindings"].get(str(required.relative_to(ROOT)))
            == native.file_hash(required),
            "Missing binding " + required.name,
        )
    for path, expected in seal["bindings"].items():
        bound = (ROOT / path).resolve()
        native.check(
            bound.is_relative_to(ROOT) and native.file_hash(bound) == expected,
            "Changed freeze binding " + path,
        )
    required = {"pixels.zip", *(s + ".emissions.jsonl.gz" for s in SPLITS)}
    check_files(p, seal, required)
    checked_images = set()
    with ZipFile(p.parent / "pixels.zip") as archive:
        for split in SPLITS:
            emissions = native.records(p.parent / (split + ".emissions.jsonl.gz"))
            for row, case in zip(roster(split), emissions, strict=True):
                native.check(
                    (row["id"], row["component"], row["png_sha256"])
                    == (case["id"], case["component"], case["source"]),
                    "Incomplete source order",
                )
                images = [case["source"]]
                for span, decision in zip(row["words"], case["words"], strict=True):
                    native.check(
                        all(
                            span[k] == decision[k]
                            for k in (
                                "id",
                                "position",
                                "word",
                                "start",
                                "end",
                                "form_sha256",
                                "focal_png",
                                "oov",
                                "unseen_sign_cells",
                            )
                        )
                        and set(decision["arms"]) == ARMS
                        and all(
                            isinstance(v, dict) and v for v in decision["arms"].values()
                        ),
                        "Incomplete or mismatched word output",
                    )
                    images.append(span["focal_png"])
                for key in images:
                    if key not in checked_images:
                        native.check(
                            native.H(archive.read(key + ".png")) == key,
                            "Missing authentic PNG",
                        )
                        checked_images.add(key)


def aligned_labels(row, record):
    cols = [
        record.get(k, "").split() if isinstance(record.get(k), str) else []
        for k in FIELDS
    ]
    lengths = [len(row["words"]), *map(len, cols)]
    valid = [len(pair) == 2 and all(pair) for pair in (v.split("|") for v in cols[1])]
    aligned = lengths[0] > 0 and len(set(lengths)) == 1 and all(valid)
    labels = []
    for i, span in enumerate(row["words"]):
        lemma, citation = cols[1][i].split("|") if aligned else (None, None)
        labels.append(
            dict(
                id=span["id"],
                word=span["word"],
                position=i,
                lemma_id=lemma,
                lemma_form=citation,
                transliteration=cols[0][i] if aligned else None,
                upos=cols[2][i] if aligned else None,
                grammatical_gloss=cols[3][i] if aligned else None,
            )
        )
    return {
        "id": row["id"],
        "corpus": row["corpus"],
        "row": row["row"],
        "component": row["component"],
        "alignment": {
            "aligned": aligned,
            "counts": dict(zip(("words", *FIELDS), lengths, strict=True)),
            "invalid_lemma_positions": [i for i, good in enumerate(valid) if not good],
        },
        "publisher_address": row.get("publisher_address"),
        "labels": labels,
    }


def references(split, *, freeze_path, freeze_sha256):
    """Read only the enrolled publisher rows, after authenticating both new split emissions."""
    native.check(split in SPLITS, "Unknown split")
    authenticate(freeze_path, freeze_sha256)
    seal = json.loads(RECEIPT.read_bytes())

    with ExitStack() as stack:
        files = {}
        for series, expected in seal["publisher_sha256"].items():
            path = original(f"tla_{series}.jsonl")
            native.check(
                native.file_hash(path) == expected, "Publisher edition mismatch"
            )
            files[series] = stack.enter_context(path.open("rb"))
        for row in roster(split):
            loc = row["publisher_address"]
            stream = files[row["corpus"]]
            stream.seek(loc["offset"])
            buf = stream.read(loc["length"])
            native.check(
                native.H(buf) == loc["record_sha256"], "Publisher address mismatch"
            )
            raw = json.loads(buf)
            native.check(
                native.H(native.dump(native.encode(raw["hieroglyphs"], "source")))
                == row["source_sha256"],
                "Publisher word layout mismatch",
            )
            yield aligned_labels(row, raw)
