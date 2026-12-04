"""Seal source-only Egyptian translation outputs and the local-model routing decisions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from ilm.visual_lm.tla_routing import selective_route
from scripts.etym import tla_translation_data as data

ROOT = data.ROOT
PUBLIC = ROOT / "references/evidence/tla_translation"
PANEL = ROOT / "references/evidence/tla_translation_assessment"
MODEL = ROOT / "models/tla_analogical_writer"
PROTOCOL = ROOT / "references/tla_translation_release_protocol.md"
SPLITS = {"dev": "", "test": "test_"}
MODES = {"learned": "edited", "nearest": "retrieval", "shuffled": "shuffled"}


def read_json(path):
    return json.loads(path.read_bytes())


def native_length(words):
    return sum(map(len, words)) + max(0, len(words) - 1)


def check_result(result, mode, training, surfaces):
    if result["mode"] != mode or result["stop"] != "end_of_template":
        raise ValueError("Wrong translation mode or stop")
    template = training[result["training_id"]]
    base = data.read(result["base_png"])
    output = data.read(result["png"])
    if template.target != base or native_length(output) != result["length"]:
        raise ValueError("Translation base or physical output length differs")
    changed = output != base
    if changed != result["changed"] or (output in surfaces) != result["verbatim_train"]:
        raise ValueError("Wrong edit or whole-wording membership")
    if mode == "retrieval" and changed:
        raise ValueError("Intact retrieval changed its translation")
    if changed:
        trace = result["trace"]
        start, end = trace["target_old"]
        begin, finish = trace["target_new"]
        if not (
            0 <= start <= end <= len(base)
            and begin == start
            and begin <= finish <= len(output)
        ):
            raise ValueError("Invalid German edit interval")
        replacement = data.words(trace["replacement"])
        if (
            output[begin:finish] != replacement
            or base[:start] + replacement + base[end:] != output
        ):
            raise ValueError("Substitution does not reconstruct the visible answer")
        if not trace["witness_ids"] or any(
            witness not in training or witness == template.id
            for pair in trace["witness_ids"]
            for witness in pair
        ):
            raise ValueError("Unaddressed or self-supported edit")
    return template


def bindings(preparation, dev, test, fitted):
    pins = {}

    def pin(path, expected=None):
        digest = data.file_hash(path)
        if expected is not None and expected != digest:
            raise ValueError(f"Changed release member {path.name}")
        pins[str(path.resolve().relative_to(ROOT))] = digest

    pin(data.RECEIPT, preparation)
    prep = read_json(data.RECEIPT)
    for name, h in prep["files"].items():
        path = data.PUBLIC / name
        if name not in {"dev.references.jsonl.gz", "test.references.jsonl.gz"}:
            pin(path, h)
    for pre, h in (("", dev), ("test_", test)):
        path = PANEL / (pre + "reservation.json")
        pin(path, h)
        if read_json(path)["preparation_sha256"] != preparation:
            raise ValueError("Mismatched prefit roster")
    pin(MODEL / "fit.json", fitted)
    fit = read_json(MODEL / "fit.json")
    for name, digest in fit["pins"].items():
        pin(ROOT / name, digest)
    if not fit["files"]:
        raise ValueError("Missing deployable files")
    for name, h in fit["files"].items():
        if Path(name).name != name:
            raise ValueError("Nonlocal model file")
        pin(MODEL / name, h)
    for p in (
        Path(__file__),
        Path(data.__file__),
        ROOT / "ilm/visual_lm/tla_routing.py",
        PROTOCOL,
        data.PROTOCOL,
        ROOT / "references/tla_translation_assessment_protocol.md",
        ROOT / "references/tla_analogical_writer_protocol.md",
        ROOT / "ilm/visual_lm/tla_analogical_writer.py",
        ROOT / "scripts/write_tla_analogy.py",
    ):
        pin(p)
    return pins


def cohort(split, prefix, stage, writer, training, surfaces):
    reservation = read_json(PANEL / (prefix + "reservation.json"))
    rows = []
    with ZipFile(stage / (prefix + "pixels.zip"), "w") as z:
        stored = set()

        def image(raw):
            h = sha256(raw).hexdigest()
            if h not in stored:
                z.writestr(ZipInfo(h + ".png"), raw)
                stored.add(h)
            return h

        for src, r in zip(data.inputs(split), reservation["cases"], strict=True):
            h = image(src.png)
            if (src.id, src.component, h) != (
                r["id"],
                r["component"],
                r["source"],
            ) or data.read(src.png) != src.source:
                raise ValueError("Incorrect reserved source")
            start = perf_counter()
            results = writer.predict_all(src.png)
            elapsed = perf_counter() - start
            arms = {}
            for arm, mode in MODES.items():
                result = dict(results[mode])
                check_result(result, mode, training, surfaces)
                result["png"] = image(result["png"])
                result["base_png"] = image(result["base_png"])
                arms[arm] = result
            base = arms["nearest"]
            if any(
                a["base_png"] != base["png"] or a["training_id"] != base["training_id"]
                for a in arms.values()
            ):
                raise ValueError("Controls retrieved different training evidence")
            route = selective_route(src.source, training[base["training_id"]].source)
            rows.append(
                dict(
                    id=src.id,
                    component=src.component,
                    corpus=src.corpus,
                    source=h,
                    donor_id=r["donor_id"],
                    arms=arms,
                    route=route,
                    seconds_all_modes=elapsed,
                )
            )
    for i, row in enumerate(rows):
        donor = rows[(i + 1) % len(rows)]
        if donor["id"] != row["donor_id"] or donor["component"] == row["component"]:
            raise ValueError("Unexpected donor")
        row["arms"]["exchanged"] = donor["arms"]["learned"]
    (stage / (prefix + "emissions.json")).write_bytes(
        data.dump({"cases": rows}) + b"\n"
    )


def verify(pins):
    seal = read_json(PUBLIC / "freeze.json")
    expected = {
        pre + name
        for pre in SPLITS.values()
        for name in ("emissions.json", "pixels.zip")
    }
    if set(seal["files"]) != expected or seal["bindings"] != pins:
        raise ValueError("Incomplete release or altered bindings")
    for name, h in seal["files"].items():
        if data.file_hash(PUBLIC / name) != h:
            raise ValueError("Changed release file")
    return data.file_hash(PUBLIC / "freeze.json")


def freeze(args):
    from ilm.visual_lm.tla_analogical_writer import EgyptianWriter

    pins = bindings(
        args.preparation_sha256, args.dev_sha256, args.test_sha256, args.fit_sha256
    )
    if PUBLIC.exists():
        return verify(pins)
    start = perf_counter()
    writer = EgyptianWriter.load(MODEL)
    rows = list(data.train())
    training = {r.id: r for r in rows}
    if len(training) != len(rows):
        raise ValueError("Repeated fit IDs")
    surfaces = {r.target for r in rows}
    with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        for split, prefix in SPLITS.items():
            cohort(split, prefix, stage, writer, training, surfaces)
        files = {p.name: data.file_hash(p) for p in stage.iterdir()}
        (stage / "freeze.json").write_bytes(
            data.dump(dict(files=files, bindings=pins, seconds=perf_counter() - start))
            + b"\n"
        )
        stage.rename(PUBLIC)
    return verify(pins)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("preparation", "dev", "test", "fit"):
        p.add_argument("--" + name + "-sha256", required=True)
    print(freeze(p.parse_args()), flush=True)
