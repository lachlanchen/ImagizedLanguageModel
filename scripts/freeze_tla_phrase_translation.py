"""Seal standalone Egyptian phrase translations, witnessed derivations and CPU timings."""

import argparse
from collections import Counter
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile, ZipInfo

from scripts.etym import tla_phrase_translation_data as data
from scripts.etym import tla_translation_data as native
from scripts.freeze_tla_translation import native_length
from scripts.score_tla_translation import text_readback


ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/tla_phrase_translation"
PANEL = ROOT / "references/evidence/tla_phrase_assessment/reservation.json"
MODEL = ROOT / "models/tla_phrase_writer"
SPLITS = {"dev": "", "test": "test_"}
MODES = ("context", "ink", "nearest")


def read(path):
    return json.loads(path.read_bytes())


def bindings(prep_hash, panel_hash, model_hash):
    pins = {}

    def pin(path, expected=None):
        path = path.resolve()
        name = str(path.relative_to(ROOT))
        checksum = native.file_hash(path)
        if expected is not None and checksum != expected:
            raise ValueError(f"Changed phrase release input {name}")
        pins[name] = checksum

    pin(data.RECEIPT, prep_hash)
    pin(PANEL, panel_hash)
    pin(MODEL / "fit.json", model_hash)
    prep = read(data.RECEIPT)
    fit = read(MODEL / "fit.json")
    for name, sha in prep["files"].items():
        pin(data.PUBLIC / name, sha)
    for name, sha in prep["bindings"].items():
        pin(ROOT / name, sha)
    for split in SPLITS:
        archive = data.upstream.checked(split, "sources.zip")
        pin(archive, prep["archive_sha256"][split])
    pin(data.PROTOCOL, prep["protocol_sha256"])
    pin(Path(data.__file__), prep["api_sha256"])
    pin(
        ROOT / "references/tla_phrase_assessment_protocol.md",
        read(PANEL)["protocol_sha256"],
    )
    fit_pins = fit["bindings"]
    for path, sha in fit_pins.items():
        pin(ROOT / path, sha)
    if {panel_hash, prep_hash} - set(fit_pins.values()):
        raise ValueError("Fit omits a pre-fit enrollment")
    for name, sha in fit["files"].items():
        if Path(name).name != name:
            raise ValueError("Invalid model filename")
        pin(MODEL / name, sha)
    for p in (
        Path(__file__),
        ROOT / "references/tla_phrase_release_protocol.md",
        ROOT / "scripts/freeze_tla_translation.py",
        ROOT / "scripts/score_tla_translation.py",
        native.checked("train.readings.json"),
    ):
        pin(p)
    return pins


def path_summary(sequence, source, path, training, expand):
    """Reconstruct every output word slot from the actual ordered FIT witnesses."""
    target = []
    cursor = 0
    counts = Counter()
    for edge in path:
        start, end = edge["start"], edge["end"]
        if not (start == cursor < end <= len(source) and end - start <= 3):
            raise ValueError("Selected edges do not partition the input")
        witness = edge["witness"]
        row = training[witness["id"]]
        j, k = witness["target"]
        a, b = witness["source"]
        fit_source = tuple(w for w in row.source if w)
        if not (
            row.component == witness["component"]
            and 0 <= j <= k <= len(row.target)
            and 0 <= a < b <= len(fit_source)
            and b - a == end - start
            and k - j <= 6
        ):
            raise ValueError("Misaddressed phrase witness")
        words = native.words(expand(edge["target_ids"]))
        if words != row.target[j:k]:
            raise ValueError("German phrase differs from its original FIT words")
        if (edge["out_start"], edge["out_end"]) != (
            len(target),
            len(target) + len(words),
        ):
            raise ValueError(
                "Recorded output span differs from concatenated German slots"
            )
        if words:
            counts["emitting_edges"] += 1
            counts["different_witness_spelling"] += source[start:end] != fit_source[a:b]
        elif end - start != 1:
            raise ValueError("A silent edge must consume one witnessed word")
        else:
            counts["silent_edges"] += 1
        target.extend(words)
        cursor = end
    if cursor != len(source) or tuple(target) != sequence:
        raise ValueError("Phrase path does not reconstruct the complete reply")
    return {
        key: counts[key]
        for key in ("emitting_edges", "different_witness_spelling", "silent_edges")
    }


def attach_donors(rows):
    if len({r["component"] for r in rows}) < 2 or len({r["id"] for r in rows}) != len(
        rows
    ):
        raise ValueError("Exchange needs unique cases and distinct components")
    for i, r in enumerate(rows):
        for delta in range(1, len(rows)):
            donor = rows[(i + delta) % len(rows)]
            if donor["component"] != r["component"]:
                break
        if r["donor_id"] != donor["id"]:
            raise ValueError("Different exchange donor from the registered source")
        r["arms"]["exchanged"] = donor["arms"]["context"]


def release_split(split, stage, runtime, training, surfaces, readings):
    prefix = SPLITS[split]
    roster = read(PANEL)
    data_panel = [r["id"] for r in data.source_rows(split, panel=True)]
    if data_panel != roster["panel"][split]:
        raise ValueError("Independent panels differ")
    rows = []
    with ZipFile(stage / (prefix + "pixels.zip"), "w") as bank:
        images = set()

        def store(raw):
            key = native.H(raw)
            if key not in images:
                bank.writestr(ZipInfo(key + ".png"), raw)
                images.add(key)
            return key

        for src, reserved in zip(
            data.inputs(split), roster["cases"][split], strict=True
        ):
            source_hash = store(src.png)
            if (src.id, src.component, source_hash) != (
                reserved["id"],
                reserved["component"],
                reserved["source"],
            ):
                raise ValueError("Wrong source enrollment")
            source = tuple(w for w in src.source if w)
            arms, timings = {}, {}
            for mode in MODES:
                start, cpu = perf_counter(), process_time()
                emitted = dict(runtime.predict(src.png, mode=mode))
                timings[mode] = {
                    "wall": perf_counter() - start,
                    "cpu": process_time() - cpu,
                }
                raw = emitted.pop("png")
                seq = native.read(raw)
                if (
                    native.words(emitted.pop("sequence")) != seq
                    or emitted["length"] != native_length(seq)
                    or emitted["stop"] != ("eos" if seq else "empty")
                ):
                    raise ValueError(
                        "Physical answer or termination differs from prediction"
                    )
                fit_verbatim = seq in surfaces
                if (
                    "verbatim_train" in emitted
                    and emitted["verbatim_train"] != fit_verbatim
                ):
                    raise ValueError("Inconsistent training membership")
                text, ambiguous = text_readback(seq, readings)
                emitted.update(
                    png=store(raw),
                    text=text,
                    ambiguous_ink=ambiguous,
                    verbatim_train=fit_verbatim,
                )
                trace = emitted["trace"]
                if mode == "nearest" or emitted["status"] == "fallback_nearest":
                    if seq != training[trace["training_id"]].target:
                        raise ValueError("Retrieval differs from its training answer")
                    emitted["composition"] = None
                else:
                    emitted["composition"] = path_summary(
                        seq, source, trace["segments"], training, runtime.expand
                    )
                    if (
                        mode == "ink"
                        and emitted["composition"]["different_witness_spelling"]
                    ):
                        raise ValueError("Exact-ink phrase used a different spelling")
                arms[mode] = emitted
            for arm in ("context", "ink"):
                if (
                    arms[arm]["status"] == "fallback_nearest"
                    and arms[arm]["png"] != arms["nearest"]["png"]
                ):
                    raise ValueError("Fallback and nearest returned different pictures")
            rows.append(
                dict(
                    id=src.id,
                    component=src.component,
                    corpus=src.corpus,
                    row=src.row,
                    source=source_hash,
                    donor_id=reserved["donor_id"],
                    arms=arms,
                    timings=timings,
                )
            )
    attach_donors(rows)
    (stage / (prefix + "emissions.json")).write_bytes(
        native.dump({"cases": rows}) + b"\n"
    )
    return len(rows)


def freeze(prep_hash, panel_hash, model_hash):
    pins = bindings(prep_hash, panel_hash, model_hash)
    if PUBLIC.exists():
        seal = read(PUBLIC / "freeze.json")
        if seal["bindings"] != pins or set(seal["files"]) != data.upstream.REQUIRED:
            raise ValueError("Different native release already exists")
        for name, sha in seal["files"].items():
            if native.file_hash(PUBLIC / name) != sha:
                raise ValueError("Published phrase translations changed")
        return native.file_hash(PUBLIC / "freeze.json")
    from ilm.tla_phrase_writer import PhraseWriter

    start, cpu = perf_counter(), process_time()
    runtime = PhraseWriter.load(MODEL)
    load_seconds = perf_counter() - start
    training = {r.id: r for r in data.train()}
    if len(training) != read(data.RECEIPT)["fit_rows"]:
        raise ValueError("Incomplete FIT bank")
    surfaces = {r.target for r in training.values()}
    readings = native.readings()
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        sizes = {
            s: release_split(s, stage, runtime, training, surfaces, readings)
            for s in SPLITS
        }
        files = {p.name: native.file_hash(p) for p in sorted(stage.iterdir())}
        seal = dict(
            bindings=pins,
            files=files,
            cases=sizes,
            load_seconds=load_seconds,
            seconds=perf_counter() - start,
            cpu_seconds=process_time() - cpu,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        (stage / "freeze.json").write_bytes(native.dump(seal) + b"\n")
        stage.rename(PUBLIC)
    return native.file_hash(PUBLIC / "freeze.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("preparation", "panel", "fit"):
        parser.add_argument("--" + arg + "-sha256", required=True)
    opts = parser.parse_args()
    print(
        freeze(opts.preparation_sha256, opts.panel_sha256, opts.fit_sha256), flush=True
    )
