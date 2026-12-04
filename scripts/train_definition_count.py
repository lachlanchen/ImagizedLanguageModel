"""Count and seal definition-writing actions from the internal training partition."""

import argparse
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from ilm import definition_count as model
from ilm import derivative_ink as ink
from scripts.etym import affix_definition_data as old
from scripts.etym import definition_count_data as data


ROOT = old.ROOT
FIT = ROOT / "models/definition_count_writer"
PROTOCOL = ROOT / "references/definition_count_writer_protocol.md"
ASSESS = ROOT / "references/definition_count_assessment_protocol.md"


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def bindings(paths):
    return {str(path.relative_to(ROOT)): old.sha(path) for path in paths}


def source_image(row, gloss=None):
    image = ink.source(row["head"], row["base"], row["affix"], row["base_gloss"] if gloss is None else gloss)
    if gloss is None:
        old.check(old.digest(image) == row["source"], "Source pixels differ")
    return image


def train(reservation_sha):
    if FIT.exists():
        raise FileExistsError(FIT)
    old.read(data.RESERVATION, reservation_sha)
    paths = [Path(model.__file__), Path(ink.__file__), Path(data.__file__), Path(__file__).resolve(),
             data.RECEIPT, data.PUBLIC / "train.jsonl.gz", data.RESERVATION, ASSESS, PROTOCOL]
    pins = bindings(paths)
    start, cpu = perf_counter(), process_time()
    trainer = model.Trainer()
    nrows = senses = 0
    for row in data.train():
        page = model.Page.read(source_image(row))
        for text in row["definitions"]:
            trainer.observe(page, model.target_words(ink.answer(text)))
            senses += 1
        nrows += 1
    with TemporaryDirectory(dir=FIT.parent) as tmp:
        stage = Path(tmp) / "state"
        stage.mkdir()
        for mode in model.MODES:
            (stage / (mode + ".json.gz")).write_bytes(trainer.pack(mode))
        files = {p.name: old.sha(p) for p in stage.iterdir()}
        old.check(pins == bindings(paths), "A training input changed")
        receipt = dict(bindings=pins, files=files, rows=nrows, senses=senses,
                       word_exposures=trainer.token_count, literal_vocabulary=len(trainer.words),
                       nonblank_cells=sum(trainer.glyph_counts), history_tables={m:len(t) for m,t in trainer.tables.items()},
                       affinity=sorted(os.sched_getaffinity(0)), elapsed=perf_counter()-start,
                       cpu_seconds=process_time()-cpu, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (stage / "fit.json").write_bytes(encode(receipt))
        sample = next(data.train())
        for mode in model.MODES:
            check = model.Model.load(stage, mode)
            page = model.Page.read(source_image(sample))
            old.check(check.score(page, model.target_words(ink.answer(sample["definitions"][0]))) > 0,
                      "Invalid restored probability")
        stage.rename(FIT)
    return old.sha(FIT / "fit.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reservation-sha", required=True)
    print(train(p.parse_args().reservation_sha), flush=True)
