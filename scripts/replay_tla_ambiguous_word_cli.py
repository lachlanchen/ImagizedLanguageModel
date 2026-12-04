"""Replay the earliest multiword line containing a spelling with two distinct FIT lemma IDs."""

from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.etym import tla_word_reading_data as data
from scripts.replay_tla_word_reading_cli import (
    PUBLIC,
    MODEL,
    OUTPUT,
    canonical,
    verify_bound,
)


def main():
    preceding = OUTPUT / "replay.json"
    assert (
        data.file_hash(preceding)
        == "ce08a6f77bf3e9787cc268be6629c646d951ff21152381d0255283041facc357"
    )
    prior = json.loads(preceding.read_bytes())
    assert data.file_hash(PUBLIC / "freeze.json") == prior["freeze_sha256"]
    assert data.file_hash(data.RECEIPT) == prior["preparation_sha256"]
    seal = json.loads((PUBLIC / "freeze.json").read_bytes())
    verify_bound(data.ROOT, seal["bindings"])
    verify_bound(PUBLIC, seal["files"])
    model = json.loads((MODEL / "fit.json").read_bytes())
    verify_bound(data.ROOT, model["bindings"])
    verify_bound(MODEL, model["files"])
    ids = defaultdict(set)
    for line in data.records(data.checked("fit.jsonl.gz")):
        for w, a in zip(line["words"], line["labels"], strict=True):
            assert a["id"] == w["id"]
            ids[w["form_sha256"]].add(a["lemma_id"])
    for line_index, line in enumerate(data.inputs()):
        multiple = [w for w in line.words if len(ids[w.form_sha256]) > 1]
        if len(line.words) >= 2 and multiple:
            break
    else:
        raise ValueError("No eligible multiword input")
    expected = next(
        r
        for i, r in enumerate(data.records(PUBLIC / "emissions.jsonl.gz"))
        if i == line_index
    )
    assert (line.id, line.png_sha256) == (expected["id"], expected["source"])
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.png"
        source.write_bytes(line.png)
        answers = {}
        by_mode = {}
        for mode in ("context", "focal", "majority"):
            output = Path(tmp) / (mode + ".json")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.read_tla_words",
                    "--source",
                    str(source),
                    "--mode",
                    mode,
                    "--model",
                    str(MODEL),
                    "--output",
                    str(output),
                ],
                cwd=data.ROOT,
                check=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
            answers[mode] = json.loads(output.read_bytes())
            truth = dict(
                words=[w["arms"][mode] for w in expected["words"]],
                source_sha256=line.png_sha256,
                mode=mode,
            )
            assert canonical(truth) == canonical(answers[mode])
            by_mode[mode] = dict(
                raw_cli_sha256=data.file_hash(output),
                candidate_records=sum(len(w["candidates"]) for w in truth["words"]),
            )
            assert all(
                len(answers[mode]["words"][w.position]["marginals"]["lemma_id"]) > 1
                for w in multiple
            )
    differences = sum(
        c["marginals"]["lemma_id"] != f["marginals"]["lemma_id"]
        for c, f in zip(
            answers["context"]["words"], answers["focal"]["words"], strict=True
        )
    )
    dest = data.PUBLIC.parent / "tla_word_reading_cli_multilemma"
    dest.mkdir(exist_ok=True)
    result = dict(
        previous_first_case_sha256=data.file_hash(preceding),
        freeze_sha256=prior["freeze_sha256"],
        code_sha256=data.file_hash(__file__),
        selection=__doc__,
        zero_based_source_index=line_index,
        id=line.id,
        source_png_sha256=line.png_sha256,
        word_positions=len(line.words),
        multi_lemma_fit_positions=len(multiple),
        context_vs_focal_lemma_distribution_differences=differences,
        cli_replays=by_mode,
        held_reference_access=False,
    )
    for filename, raw in (
        ("source.png", line.png),
        (
            "replay.json",
            (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode(),
        ),
    ):
        p = dest / filename
        if p.exists() and p.read_bytes() != raw:
            raise ValueError("Changed " + filename)
        p.write_bytes(raw)
    print(data.file_hash(dest / "replay.json"))


if __name__ == "__main__":
    main()
