"""Replay the source-order successes and errors as public reader-output strips."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from ilm.printed_derivative import Reader
from scripts.define_from_scan import analyze
from scripts.etym import affix_definition_data as data
from scripts.etym import printed_derivative_heads as sources
from scripts.freeze_printed_derivative import OUT as NATIVE

ASSESS = NATIVE.with_name("printed_head_assessment")
OUT = NATIVE.with_name("printed_head_cli_specimens")
ASSESS_SHA = "50dfe7e48b9a35425966514c1661c0c063e7cc053ca513405c452c00f6598e83"


def examples(rows):
    for split in ("dev", "test"):
        priority = [r for r in rows if r["split"] == split and r["priority"] and not r["seen"]]
        for correct in (True, False):
            name = "first_correct" if correct else "first_failure"
            yield split, name, next(r for r in priority if r["arms"]["pooled"]["all_hit"] == correct)
        for name, predicate in (
            ("first_spelling_error", lambda r: not r["arms"]["pooled"]["head_hit"]),
            ("first_gain_vs_literal", lambda r: r["arms"]["pooled"]["all_hit"] and not r["arms"]["literal"]["all_hit"]),
        ):
            match = next((r for r in priority if predicate(r)), None)
            if match:
                yield split, name, match


def main():
    score = data.read(ASSESS / "result.json", ASSESS_SHA)
    rows = list(data.records(ASSESS / "rows.jsonl.gz", score["files"]["rows.jsonl.gz"]))
    release = data.read(NATIVE / "freeze.json", score["native"])
    emitted = {r["source"]: r["arms"]["pooled"] for r in data.records(
        NATIVE / "emissions.jsonl.gz", release["files"]["emissions.jsonl.gz"])}
    if OUT.exists():
        raise FileExistsError(OUT)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    reader = Reader.load()
    cases = []
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "outputs"
        stage.mkdir()
        for split, name, row in examples(rows):
            raw = sources.png(row["source"])
            data.check(data.digest(raw) == row["source"], "Different input crop")
            files, trace = analyze(reader, raw, "pooled", analysis_only=True, early=True)
            frozen = dict(emitted[row["source"]])
            data.check(data.digest(files["head.png"]) == frozen.pop("canonical_head_png"), "Different head ink")
            data.check(trace["analysis"] == frozen, "Different model answer")
            directory = stage / split / name
            directory.mkdir(parents=True)
            files["analysis.json"] = (json.dumps(trace, indent=2) + "\n").encode()
            for filename, content in files.items():
                (directory / filename).write_bytes(content)
            cases.append(dict(split=split, selection=name, id=row["id"], source=row["source"],
                              book=row["book"], page=row["location"]["page"],
                              expected={k:row[k] for k in ("head", "base", "affix")}, returned=frozen,
                              files={str((directory / n).relative_to(stage)):data.digest(c) for n,c in files.items()}))
        receipt = dict(native_sha256=score["native"], assessment_sha256=ASSESS_SHA,
                       script_sha256=data.sha(Path(__file__)), cases=cases)
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(OUT)
    print(data.sha(OUT / "receipt.json"), flush=True)


if __name__ == "__main__":
    main()
