"""Bind the fixed routing decision to the closest FIT translation before grading."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ilm.visual_lm.tla_analogical_writer import EgyptianWriter
from scripts.etym import tla_translation_data as data
from scripts.freeze_tla_translation import read_json
from scripts.translate_tla_glossary_assisted import MODEL, decide

SOURCE = data.ROOT / "references/evidence/tla_lexical_cue_release"
OUT = data.ROOT / "references/evidence/tla_glossary_routing"
PROTOCOL = data.ROOT / "references/tla_glossary_cost_protocol.md"


def bind(expected):
    if data.file_hash(SOURCE / "freeze.json") != expected:
        raise ValueError("Unexpected native freeze")
    seal = read_json(SOURCE / "freeze.json")
    fit = MODEL / "fit.json"
    pins = dict(seal["bindings"])
    for path in (
        Path(__file__),
        PROTOCOL,
        data.ROOT / "scripts/translate_tla_glossary_assisted.py",
        data.ROOT / "ilm/visual_lm/tla_routing.py",
        SOURCE / "freeze.json",
    ):
        pins[str(path.resolve().relative_to(data.ROOT))] = data.file_hash(path)
    for name, h in seal["files"].items():
        if data.file_hash(SOURCE / name) != h:
            raise ValueError("Changed native release member")
    if (
        not seal["passed"]
        or data.file_hash(fit) != pins[str(fit.relative_to(data.ROOT))]
    ):
        raise ValueError("Native qualification or model differs")
    if OUT.exists():
        result = read_json(OUT / "plan.json")
        if result["bindings"] != pins:
            raise ValueError("Prior routing plan differs")
        return data.file_hash(OUT / "plan.json")
    start = perf_counter()
    writer = EgyptianWriter.load(MODEL)
    load_seconds = perf_counter() - start
    cases = {}
    for split, prefix in (("dev", ""), ("test", "test_")):
        cases[split] = []
        native = read_json(SOURCE / (prefix + "emissions.json"))
        with ZipFile(SOURCE / (prefix + "pixels.zip")) as images:
            for row in native["cases"]:
                raw = images.read(row["source"] + ".png")
                start = perf_counter()
                answer, route = decide(writer, raw)
                seconds = perf_counter() - start
                saved = row["arms"]["nearest"]
                if (
                    route["source"],
                    route["nearest_png"],
                    route["training_id"],
                    answer["stop"],
                ) != (row["source"], saved["png"], saved["training_id"], saved["stop"]):
                    raise ValueError(
                        "Router failed to restore the addressed native reply"
                    )
                cases[split].append(
                    dict(
                        id=row["id"],
                        component=row["component"],
                        seconds=seconds,
                        **route,
                    )
                )
    with TemporaryDirectory(dir=OUT.parent) as temp:
        stage = Path(temp) / "routing"
        stage.mkdir()
        (stage / "plan.json").write_bytes(
            data.dump(dict(bindings=pins, cases=cases, load_seconds=load_seconds))
            + b"\n"
        )
        stage.rename(OUT)
    return data.file_hash(OUT / "plan.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-sha256", required=True)
    print(bind(parser.parse_args().native_sha256))
