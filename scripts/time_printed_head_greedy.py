"""Time the original greedy optical answer against the exact majority shortcut."""

from pathlib import Path
import os
from statistics import median
from time import perf_counter

import cv2
import torch

from ilm.printed_derivative import Reader
from scripts.etym import affix_definition_data as data
from scripts.etym import printed_derivative_heads as sources
from scripts.freeze_printed_derivative import OUT, encode

CLOCK = "3b596e2f2e6ac67f70c0a81319a59612d1c5ca46c30862e422f3c12c7aac7526"
COMPARE = OUT.with_name("printed_head_fast_path")


def main():
    target = COMPARE / "greedy_clock.json"
    if target.exists():
        raise FileExistsError(target)
    clock = data.read(COMPARE / "result.json", CLOCK)
    frozen = data.read(OUT / "freeze.json", clock["native_sha256"])
    rows = list(data.records(OUT / "emissions.jsonl.gz", frozen["files"]["emissions.jsonl.gz"]))
    by_source = {r["source"]: r for r in rows}
    sample = clock["sample"]
    images = [sources.png(key) for key in sample]
    data.check(all(data.digest(raw) == key for raw, key in zip(images, sample, strict=True)), "Different crop")
    expected = {}
    for mode in ("greedy", "pooled"):
        expected[mode] = [{k: v for k,v in by_source[key]["arms"][mode].items() if k != "canonical_head_png"}
                          for key in sample]
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reader = Reader.load()

    def evaluate(mode):
        start = perf_counter()
        answers = [reader.predict(raw, mode, early=(mode == "pooled")) for raw in images]
        elapsed = perf_counter() - start
        data.check(answers == expected[mode], "Different complete answers")
        return elapsed

    modes = ("greedy", "pooled")
    for mode in modes:
        evaluate(mode)
    times = {mode: [] for mode in modes}
    for trial in range(6):
        for mode in (modes if trial % 2 == 0 else reversed(modes)):
            times[mode].append(evaluate(mode))
    medians = {k: median(v) for k,v in times.items()}
    result = dict(prior_clock_sha256=CLOCK, native_sha256=clock["native_sha256"],
                  protocol_sha256=data.sha(data.ROOT / "references/printed_head_greedy_clock_protocol.md"),
                  script_sha256=data.sha(Path(__file__)), sample=sample, affinity=sorted(os.sched_getaffinity(0)),
                  samples=len(images), seconds=times, medians=medians,
                  shortcut_over_greedy=medians["pooled"]/medians["greedy"])
    with target.with_suffix(".tmp").open("xb") as out:
        out.write(encode(result))
    target.with_suffix(".tmp").rename(target)
    print(data.sha(target), flush=True)


if __name__ == "__main__":
    main()
