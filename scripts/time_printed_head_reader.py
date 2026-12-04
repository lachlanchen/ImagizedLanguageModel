"""Measure the full and exact early-return readers on the reserved original images."""

import argparse
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch

from ilm.printed_derivative import Reader, spelling_of_path
from scripts import freeze_printed_derivative as production
from scripts.etym import affix_definition_data as data

OUT = production.OUT.with_name("printed_head_fast_path")


def run(native_sha):
    if OUT.exists():
        raise FileExistsError(OUT)
    from scripts.etym import printed_derivative_heads as sources
    native = data.validate_release(production.OUT, native_sha, {"frame_weights.npz", "emissions.jsonl.gz"}, {})
    rows = list(data.records(production.OUT / "emissions.jsonl.gz", native["files"]["emissions.jsonl.gz"]))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start = perf_counter()
    reader = Reader.load()
    load_seconds = perf_counter() - start
    early = {}
    with np.load(production.OUT / "frame_weights.npz", allow_pickle=False) as arrays:
        for row in rows:
            weights = arrays[row["source"]]
            greedy = spelling_of_path(weights.argmax(-1).tolist())
            data.check(greedy == row["arms"]["greedy"]["head"], "Wrong greedy path")
            for mode in ("beam", "pooled"):
                result, skip = reader.select(weights, greedy, mode, early=True)
                expected = dict(row["arms"][mode])
                del expected["canonical_head_png"]
                data.check(result == expected, "Changed complete morphological record")
            early[row["source"]] = skip

    sample = sorted(early, key=lambda h: (data.digest(("printed-head-fast-v1|" + h).encode()), h))[:32]
    images = [sources.png(h) for h in sample]
    data.check(all(data.digest(im) == h for h, im in zip(sample, images, strict=True)), "Mismatched crop")
    expected = {r["source"]: {k:v for k,v in r["arms"]["pooled"].items() if k != "canonical_head_png"} for r in rows}

    def evaluate(shortcut):
        start = perf_counter()
        result = [reader.predict(im, "pooled", early=shortcut) for im in images]
        elapsed = perf_counter() - start
        data.check(all(output == expected[h] for h,output in zip(sample,result,strict=True)), "End-to-end replay disagrees")
        return elapsed

    times = {"full": [], "early": []}
    for shortcut in (False, True):
        evaluate(shortcut)
    for i in range(6):
        for shortcut in ((False, True) if i % 2 == 0 else (True, False)):
            times["early" if shortcut else "full"].append(evaluate(shortcut))
    m = {k: median(v) for k, v in times.items()}
    result = dict(native_sha256=native_sha, protocol_sha256=data.sha(data.ROOT / "references/printed_head_fast_path_protocol.md"),
                  script_sha256=data.sha(Path(__file__)), all_complete_comparisons=len(early)*2,
                  all_early=sum(early.values()), total_crops=len(early), sample=sample,
                  sampled_early=sum(early[h] for h in sample), cpu_affinity=sorted(os.sched_getaffinity(0)),
                  load_seconds=load_seconds, seconds=times, medians=m, full_over_early=m["full"]/m["early"] if sample else None,
                  faster=bool(sample and m["early"] < m["full"]))
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp)/"release"
        stage.mkdir()
        (stage/"result.json").write_bytes(production.encode(result))
        stage.rename(OUT)
    return data.sha(OUT / "result.json")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-sha", required=True)
    print(run(parser.parse_args().native_sha), flush=True)
