"""Replay the dense and sparse ordered writers on the frozen 32+48+48 requests."""

import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ilm.definition_count import Model
from ilm.definition_count_sparse import SparseModel
from ilm.pictured_head_analysis import JointReader
from scripts.full_definition_count import FULL, OUT, emit
from scripts.train_definition_count import FIT

EVIDENCE = OUT.parent
INTERNAL = EVIDENCE / "definition_count_writer"
DEST = EVIDENCE / "definition_count_serving"
PINS = {
    INTERNAL: "7bdd4afd0c5eab766ed27f679e669ed440912a966348326329e37e88bd82d2dd",
    OUT: "d140647ed91263480d9c8e7fe78a308a1245cf19fd2d1f2ab7183888987ee442",
}
MODELS = {"dense": Model, "sparse": SparseModel}


def digest(raw):
    return sha256(raw).hexdigest()


def load_cases(root, name, arm):
    cases = []
    with ZipFile(root / f"{name}.pixels.zip") as archive:
        def pixels(key):
            if key is None:
                return None
            raw = archive.read(key + ".png")
            if digest(raw) != key:
                raise ValueError("Image differs from its address")
            return raw

        with gzip.open(root / f"{name}.emissions.jsonl.gz") as stream:
            for line in stream:
                row = json.loads(line)
                answer = row["arms"][arm]
                cases.append((row["id"], pixels(row["source"]),
                              pixels(row.get("input_page", row["source"])),
                              pixels(answer["png"]), answer))
    return cases


def bench():
    if DEST.exists() or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Requires a fresh release and one CPU")
    for root, pin in PINS.items():
        raw = (root / "freeze.json").read_bytes()
        if digest(raw) != pin:
            raise ValueError("Changed freeze")
        for file, expected in json.loads(raw)["files"].items():
            if digest((root / file).read_bytes()) != expected:
                raise ValueError(f"Changed {file}")

    cohorts = {
        "internal": load_cases(INTERNAL, "dev", "ordered") + load_cases(INTERNAL, "test", "ordered"),
        "four_field": load_cases(OUT, "four_field", "count"),
        "unlisted": load_cases(OUT, "unlisted", "count"),
    }
    if [len(rows) for rows in cohorts.values()] != [32, 48, 48]:
        raise ValueError("Unexpected sample counts")
    start = perf_counter()
    reader = JointReader.load()
    reader_restore = perf_counter() - start
    models, restore = {}, {}
    for engine, cls in MODELS.items():
        models[engine], restore[engine] = {}, {}
        for bank, folder in (("internal", FIT), ("full", FULL)):
            start = perf_counter()
            model = cls.load(folder, "ordered")
            models[engine][bank] = model
            restore[engine][bank] = dict(seconds=perf_counter()-start,
                                         index_seconds=getattr(model, "index_seconds", None))

    mismatches = []
    trials = []
    for repeat in range(7):
        order = list(MODELS) if repeat % 2 else list(reversed(MODELS))
        for engine in order:
            for cohort, cases in cohorts.items():
                model = models[engine]["internal" if cohort == "internal" else "full"]
                frontend = reader if cohort == "unlisted" else None
                timings = []
                for source_id, raw, expected_page, expected_output, answer in cases:
                    start = perf_counter()
                    page, got, _ = emit(model, raw, frontend)
                    timings.append(perf_counter()-start)
                    if (page != expected_page or got["png"] != expected_output
                            or any(got[k] != answer[k] for k in ("text", "length", "stop"))
                            or ("status" in answer and got["status"] != answer["status"])):
                        mismatches.append(dict(repeat=repeat, engine=engine, cohort=cohort, id=source_id))
                trials.append(dict(repeat=repeat, engine=engine, cohort=cohort, seconds=sum(timings),
                                   case_seconds=timings))
    summary = {}
    for cohort in cohorts:
        times = {engine: median(t["seconds"] for t in trials if t["cohort"] == cohort
                                and t["engine"] == engine and t["repeat"] > 0) for engine in MODELS}
        summary[cohort] = dict(**times, speedup=times["dense"]/times["sparse"])
    bindings = {str(path.relative_to(EVIDENCE.parents[1])): digest(path.read_bytes()) for path in [
        Path(__file__).resolve(), EVIDENCE.parent / "definition_count_serving_protocol.md",
        EVIDENCE.parents[1] / "ilm/definition_count_sparse.py", FIT / "fit.json", FULL / "fit.json",
        *(root / "freeze.json" for root in PINS)]}
    result = dict(bindings=bindings, head_restore_seconds=reader_restore, restore=restore,
                  ordered_ids={name: [row[0] for row in cases] for name,cases in cohorts.items()},
                  parity_mismatches=mismatches, trials=trials, summary=summary,
                  peak_combined_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  cpu_affinity=sorted(os.sched_getaffinity(0)))
    with TemporaryDirectory(dir=EVIDENCE) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        (stage/"result.json").write_text(json.dumps(result, indent=2) + "\n")
        stage.rename(DEST)
    print(json.dumps(summary), len(mismatches), "parity mismatches", flush=True)


if __name__ == "__main__":
    bench()
