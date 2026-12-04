"""Compare the dedicated Shuowen lookup with the original nine-arm reader on original JPEGs."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from scripts.score_seal_gloss_cost import BASE, ROOT, NATIVE, QWEN, checked, check_file, rows, sha


NATIVE_PIN = "abc5c21b05a3fc0a554ac1d015837fa31f7bab682fac1c4a51c8203cf439162d"
QWEN_PIN = "6602b5f759a304686b74e752857821ad47ac533b6c5a26499cfb5c1c516c1b9f"
COST_PIN = "d17e1530123a01ac671f72db107b3a78e7b290da228e8765058fcbd8f66119e2"
FIELDS = ("head", "gloss", "xu_id", "text", "ref", "visual_head")
DIRECTORY = ROOT / "models/seal_gloss_reader"
OUTPUT = BASE / "seal_lexical_serving"


def record(answer):
    return {key: answer[key] for key in FIELDS}


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def original_cases():
    stored = {}
    for split in ("dev", "test"):
        with ZipFile(NATIVE / f"{split}.pixels.zip") as pixels:
            for row in rows(NATIVE / f"{split}.emissions.jsonl.gz"):
                source = row["source"]
                raw = pixels.read(source + ".jpg")
                if sha256(raw).hexdigest() != source or row["id"] in stored:
                    raise ValueError("Source digest mismatch or repeated case")
                stored[row["id"]] = (
                    {"split": split, **{k: row[k] for k in ("id", "group", "source")}},
                    raw,
                    record(row["arms"]["open_learned"]),
                )
    panel = json.loads((QWEN / "responses.json").read_bytes())["cases"]
    if len(stored) != 1386 or len(panel) != 48 or len({row["group"] for row in panel}) != 48:
        raise ValueError("Unexpected trial size")
    for item in panel:
        meta, _, _ = stored[item["id"]]
        if not all(item[key] == value for key, value in meta.items()):
            raise ValueError("Paired case addresses differ")
    return stored, [stored[row["id"]] for row in panel]


def first_process(module, example):
    _, raw, expected = example
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "source.jpg"
        rss = Path(tmp) / "peak.txt"
        path.write_bytes(raw)
        args = ["/usr/bin/time", "-o", str(rss), "-f", "%M", sys.executable, "-m", module, str(path)]
        start = perf_counter()
        process = subprocess.run(args, cwd=ROOT, check=True, capture_output=True, timeout=60)
        seconds = perf_counter() - start
        output = json.loads(process.stdout)
        return {"process_seconds": seconds, "peak_rss_kib": int(rss.read_text()),
                "equal": record(output) == expected}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lookup_sha256")
    p.add_argument("cli_sha256")
    args = p.parse_args()
    if len(os.sched_getaffinity(0)) != 1 or OUTPUT.exists():
        raise RuntimeError("Run once on one pinned CPU")
    release = checked(NATIVE, NATIVE_PIN)
    for name, pin in release["bindings"].items():
        if name.startswith("models/seal_gloss_reader/") or name in (
            "ilm/seal_gloss_reader.py", "ilm/seal_gloss.py"
        ):
            check_file(ROOT / name, pin)
    checked(QWEN, QWEN_PIN)
    check_file(BASE / "seal_gloss_cost/result.json", COST_PIN)
    code = ROOT / "ilm/seal_lexical_lookup.py"
    cli = ROOT / "scripts/lookup_seal.py"
    check_file(code, args.lookup_sha256)
    check_file(cli, args.cli_sha256)
    original, panel = original_cases()
    cold = {name: first_process(module, panel[0]) for name, module in
            (("original", "scripts.read_seal_gloss"), ("lexical", "scripts.lookup_seal"))}

    import torch
    from ilm.seal_gloss_reader import SealReader
    from ilm.seal_lexical_lookup import LexicalLookup

    torch.set_num_threads(1)
    start = perf_counter()
    reader = SealReader.load(DIRECTORY)
    restore = perf_counter() - start
    start = perf_counter()
    fast = LexicalLookup.load(DIRECTORY)
    fast_restore = perf_counter() - start

    def original_lookup(raw):
        return reader.read(raw)["arms"]["open_learned"]

    methods = {"original": original_lookup, "lexical": fast.read}
    measurements = []
    first_mismatch = None
    for run in range(7):  # First entire panel per method warms model and OS pages.
        order = ("original", "lexical") if run % 2 else ("lexical", "original")
        for name in order:
            times = []
            for meta, raw, expected in panel:
                start = perf_counter()
                answer = methods[name](raw)
                elapsed = perf_counter() - start
                if first_mismatch is None and record(answer) != expected:
                    first_mismatch = {"case": meta, "method": name, "pass": run,
                                      "expected": expected, "returned": record(answer)}
                times.append(elapsed)
            if run:
                measurements.append({"pass": run, "implementation": name, "seconds": times,
                                     "total_seconds": sum(times), "after_first_seconds": sum(times[1:])})

    checks = []
    for meta, raw, expected in original.values():
        value, diagnostics = fast.read_with_diagnostics(raw)
        returned = record(value)
        match = returned == expected
        entry = {**meta, "equal": match, "six_fields_sha256": sha256(encode(returned)).hexdigest(),
                 "route": diagnostics["route"], "retained": diagnostics["retained"]}
        if not match:
            entry.update(expected=expected, returned=returned)
        checks.append(entry)

    totals = {name: {key: median(row[key] for row in measurements if row["implementation"] == name)
                     for key in ("total_seconds", "after_first_seconds")} for name in methods}
    historical = json.loads((BASE / "seal_gloss_cost/result.json").read_bytes())
    ratio = totals["original"]["total_seconds"] / totals["lexical"]["total_seconds"]
    paths = [Path(__file__), code, cli, ROOT / "references/seal_lexical_serving_protocol.md",
             DIRECTORY / "fit.json", NATIVE / "freeze.json", QWEN / "freeze.json",
             BASE / "seal_gloss_cost/result.json"]
    passed = all(row["equal"] for row in checks) and all(item["equal"] for item in cold.values())
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        ledger = stage / "parity.jsonl.gz"
        ledger.write_bytes(gzip.compress(b"".join(map(encode, checks)), mtime=0))
        result = dict(bindings={str(path.resolve().relative_to(ROOT)): sha(path) for path in paths},
                      parity_sha256=sha(ledger), original_cases=len(checks),
                      six_field_matches=sum(row["equal"] for row in checks),
                      fields=FIELDS, accepted=passed and ratio > 1 and first_mismatch is None, cold=cold,
                      first_benchmark_discrepancy=first_mismatch,
                      panel=[m for m, _, _ in panel], times=measurements, median_seconds=totals,
                      original_over_lexical=ratio, original_load_seconds=restore, lexical_load_seconds=fast_restore,
                      historical_times=historical["times"], affinity=sorted(os.sched_getaffinity(0)),
                      combined_parent_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (stage / "result.json").write_bytes(encode(result))
        stage.rename(OUTPUT)
    print(sha(OUTPUT / "result.json"), flush=True)


if __name__ == "__main__":
    main()
