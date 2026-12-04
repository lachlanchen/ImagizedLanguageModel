"""Freeze every known and unseen word reading on both ordered source cohorts."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile, ZipInfo

from scripts.etym import tla_translation_data as native
from scripts.freeze_tla_word_reading import ADDRESS, encoded

ROOT = native.ROOT
PUBLIC = ROOT / "references/evidence/tla_open_form_reading"
ASSESS = PUBLIC.parent / "tla_open_form_assessment"
DATA = PUBLIC.parent / "tla_open_form_data"
MODEL = ROOT / "models/tla_open_spelling_reader"
OLD = ROOT / "models/tla_contextual_reader"
MODES = dict(
    backoff="ordered",
    nearest="nearest",
    bag="bag",
    context_only="context_only",
    frequency="frequency",
    original="abstain",
)


def authenticate(preparation_sha, roster_sha, fit_sha):
    pins = {}

    def pin(path, expected=None):
        actual = native.file_hash(path)
        if expected is not None and actual != expected:
            raise ValueError("Changed input: " + str(path))
        pins[str(path.resolve().relative_to(ROOT))] = actual

    for directory, name, expected in (
        (DATA, "preparation.json", preparation_sha),
        (ASSESS, "reservation.json", roster_sha),
        (MODEL, "fit.json", fit_sha),
    ):
        path = directory / name
        pin(path, expected)
        record = json.loads(path.read_bytes())
        for f, h in record.get("files", {}).items():
            location = directory / f
            # A preparation may also checksum a separate, protected edition projection.
            if directory == DATA and not location.is_file():
                continue
            pin(location, h)
    supplement = ASSESS / "shortlist_reservation.json"
    production = PUBLIC.parent / "tla_open_form_qwen/reservation.json"
    pin(supplement, "7843e56f7b541ffdf79744d0c9ffb96779f339eeb706e258d6cabdf2598d062b")
    pin(production, "6e643ad791cee2f020540bb51b552743c98542bd15243cdaa440f8b4835765cb")
    if (
        json.loads(supplement.read_bytes())["cases"]
        != json.loads(production.read_bytes())["cases"]
    ):
        raise ValueError("The two supplemental source panels differ")
    fit = json.loads((MODEL / "fit.json").read_bytes())
    for path, sha in fit["bindings"].items():
        pin(ROOT / path, sha)
    if not {roster_sha, preparation_sha} <= set(fit["bindings"].values()):
        raise ValueError("Unbound training enrollment")
    for fname, sha in json.loads((OLD / "fit.json").read_bytes())["files"].items():
        pin(OLD / fname, sha)
    for path in (
        Path(__file__),
        OLD / "fit.json",
        ROOT / "references/tla_open_form_release_protocol.md",
    ):
        pin(path)
    return pins


def validate_record(word, original, arms):
    for arm, prediction in arms.items():
        if any(prediction[key] != getattr(word, key) for key in ADDRESS):
            raise ValueError(f"{arm}: misaligned word")
    if arms["original"] != original or word.oov != (
        original["status"] == "unknown_form"
    ):
        raise ValueError("Original reader or spelling membership differs")
    if not word.oov and any(record != original for record in arms.values()):
        raise ValueError("An established reading changed")
    if word.oov:
        for arm, prediction in arms.items():
            if arm != "original" and prediction["predicted"]["lemma_id"] is None:
                raise ValueError("Open reader returned no lemma")


def freeze(preparation_sha, roster_sha, fit_sha):
    from ilm.tla_contextual_reader import Reader
    from ilm.tla_open_spelling import OpenReader
    from scripts.etym import tla_open_form_data as data

    pins = authenticate(preparation_sha, roster_sha, fit_sha)
    if PUBLIC.exists():
        previous = json.loads((PUBLIC / "freeze.json").read_bytes())
        if previous["bindings"] != pins or any(
            native.file_hash(PUBLIC / n) != h for n, h in previous["files"].items()
        ):
            raise ValueError("Existing release changed")
        return native.file_hash(PUBLIC / "freeze.json")
    load_start = perf_counter()
    reader = OpenReader.load(MODEL)
    original_reader = Reader.load(OLD)
    load_seconds = perf_counter() - load_start
    train_signs = set(data.train_palette())
    split_counts = {}
    run_start = perf_counter()
    cpu = process_time()
    with TemporaryDirectory(dir=PUBLIC.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        with ZipFile(stage / "pixels.zip", "w") as archive:
            stored = set()

            def image(raw):
                h = native.H(raw)
                if h not in stored:
                    archive.writestr(ZipInfo(h + ".png"), raw)
                    stored.add(h)
                return h

            for split in ("dev", "test"):
                counts = Counter()
                with (stage / (split + ".emissions.jsonl.gz")).open(
                    "wb"
                ) as out, gzip.GzipFile(
                    filename="", fileobj=out, mode="wb", compresslevel=3, mtime=0
                ) as ledger:
                    roster = native.records(ASSESS / (split + ".sources.jsonl.gz"))
                    for line, reserved in zip(data.inputs(split), roster, strict=True):
                        h = image(line.png)
                        if (line.id, line.component, h) != (
                            reserved["id"],
                            reserved["component"],
                            reserved["source"],
                        ):
                            raise ValueError(
                                "Inputs and independent line reservation differ"
                            )
                        if h != line.png_sha256 or native.read(line.png) != line.source:
                            raise ValueError("Unexpected source bytes or signs")
                        start = perf_counter()
                        results = reader.predict_all(line.png)
                        seconds = perf_counter() - start
                        if set(results) != set(MODES.values()):
                            raise ValueError("Incomplete mode set")
                        for mode, envelope in results.items():
                            if (
                                envelope["source_sha256"] != h
                                or envelope["mode"] != mode
                                or len(envelope["words"]) != len(line.words)
                            ):
                                raise ValueError("Wrong mode, source or word count")
                        original = original_reader.predict(line.png, mode="context")[
                            "words"
                        ]
                        words = []
                        for w, old, address in zip(
                            line.words, original, reserved["words"], strict=True
                        ):
                            if native.read(w.png) != (w.keys,):
                                raise ValueError("Changed pictured word")
                            arms = {
                                arm: results[mode]["words"][w.position]
                                for arm, mode in MODES.items()
                            }
                            validate_record(w, old, arms)
                            unseen = sum(k not in train_signs for k in w.keys)
                            item = {key: getattr(w, key) for key in ADDRESS}
                            words.append(
                                dict(
                                    **item,
                                    id=w.id,
                                    oov=w.oov,
                                    focal_png=image(w.png),
                                    unseen_sign_cells=unseen,
                                    arms=arms,
                                )
                            )
                            if any(
                                words[-1][k] != address[k]
                                for k in (
                                    *ADDRESS,
                                    "id",
                                    "oov",
                                    "focal_png",
                                    "unseen_sign_cells",
                                )
                            ):
                                raise ValueError(
                                    "Inputs and independent focal reservation differ"
                                )
                            counts["positions"] += 1
                            counts["oov"] += w.oov
                            counts["oov_with_unseen_sign"] += w.oov and unseen > 0
                        ledger.write(
                            encoded(
                                dict(
                                    id=line.id,
                                    component=line.component,
                                    source=h,
                                    words=words,
                                    seconds_all_modes=seconds,
                                )
                            )
                            + b"\n"
                        )
                        counts["lines"] += 1
                split_counts[split] = counts
        files = {p.name: native.file_hash(p) for p in stage.iterdir()}
        receipt = dict(
            bindings=pins,
            files=files,
            splits=split_counts,
            unique_pngs=len(stored),
            joint_and_original_restore_seconds=load_seconds,
            wall_seconds=perf_counter() - run_start,
            cpu_seconds=process_time() - cpu,
        )
        (stage / "freeze.json").write_bytes(encoded(receipt) + b"\n")
        stage.rename(PUBLIC)
    return native.file_hash(PUBLIC / "freeze.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("preparation", "roster", "fit"):
        p.add_argument("--" + name + "-sha256", required=True)
    args = p.parse_args()
    print(freeze(args.preparation_sha256, args.roster_sha256, args.fit_sha256))
