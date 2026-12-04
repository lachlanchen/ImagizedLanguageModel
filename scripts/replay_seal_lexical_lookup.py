"""Reproduce the registered 32-FIT lexical lookup comparison on one CPU."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import platform
from resource import getrusage, RUSAGE_SELF
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from threadpoolctl import threadpool_info

from ilm.seal_gloss import canonical
from ilm.seal_gloss_reader import SealReader, digest, dots
from ilm.seal_lexical_lookup import ERROR, FIELDS, LexicalLookup, approximate_scores, possible_rows
from scripts.etym.shuowen_codh_source import ARCHIVE

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/seal_gloss_reader"
FIT = ROOT / "references/evidence/shuowen_seal_gloss_data/fit.jsonl.gz"
FIT_SHA = "64404290766cda0857614a108c01ad17e152a4f9f8ceb5cfd213463a5c4b67e3"
MODEL_SHA = "7c974229cad6759a582eb3dad821d2d02d2320d5c2519aeab1b61bd41bcae881"


def projection(record):
    return {key: record[key] for key in FIELDS}


def record_digest(record):
    return sha256(json.dumps(record, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def dense_scores(reader, fixed, embedding):
    return 0.5 * (dots(reader.fixed, fixed) + dots(reader.embeddings, embedding))


def dense_index(reader, fixed, embedding, eligible):
    if not len(eligible):
        return None
    return int(eligible[np.argmax(dense_scores(reader, fixed, embedding)[eligible])])


def dense_read(reader, source):
    mask = canonical(source)
    if mask.any():
        address = sha256(mask.tobytes()).hexdigest()
        eligible = np.flatnonzero(reader.hashes != address)
        index = dense_index(reader, *reader.query_vectors(mask), eligible)
        if index is not None:
            return projection(reader.record(reader.rows[index]["head"], index))
    return dict.fromkeys(FIELDS)


def benchmark(methods, cases):
    seconds = {name: [] for name in methods}
    for repeat in range(6):
        for name in methods if repeat % 2 == 0 else reversed(methods):
            start = perf_counter()
            for args in cases:
                methods[name](*args)
            seconds[name].append(perf_counter() - start)
    return dict(batch_seconds=seconds, median_batch_seconds={k: median(v) for k, v in seconds.items()})


def cold_cli(raw, expected):
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.jpg"
        source.write_bytes(raw)
        times, cards = {}, {}
        for name, module in (("lookup", "scripts.lookup_seal"), ("native", "scripts.read_seal_gloss")):
            card = Path(directory) / (name + ".html")
            start = perf_counter()
            result = subprocess.run([sys.executable, "-m", module, str(source), "--model", str(MODEL),
                                     "--html", str(card)], capture_output=True, check=True, cwd=ROOT)
            times[name] = perf_counter() - start
            answer = json.loads(result.stdout)
            assert (answer if name == "lookup" else projection(answer)) == expected
            cards[name] = digest(card)
        assert cards["lookup"] == cards["native"]
        return dict(process_seconds_with_html=times, identical_html_sha256=cards["lookup"])


def run():
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus) == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert digest(MODEL / "fit.json") == MODEL_SHA
    bindings = json.loads((MODEL / "fit.json").read_bytes())["bindings"]
    assert digest(FIT) == FIT_SHA == bindings[str(FIT.relative_to(ROOT))]
    for path in ("ilm/seal_gloss_reader.py", "ilm/seal_gloss.py"):
        assert digest(ROOT / path) == bindings[path]
    start = perf_counter()
    reader = SealReader.load(MODEL)
    load_seconds = perf_counter() - start
    start = perf_counter()
    lookup = LexicalLookup(reader)
    guard_seconds = perf_counter() - start
    info = threadpool_info()
    assert all(p["num_threads"] == 1 for p in info if p["user_api"] == "blas")
    with gzip.open(FIT, "rt") as stream:
        roster = list(islice(map(json.loads, stream), 32))
    assert len(roster) == 32
    rows, images, vectors = [], [], []
    with ZipFile(ARCHIVE) as archive:
        for row in roster:
            assert row["split"] == "fit"
            source = archive.read(row["member"])
            assert sha256(source).hexdigest() == row["source"]
            mask = canonical(source)
            address = sha256(mask.tobytes()).hexdigest()
            assert mask.any() and address == row["canonical_sha256"]
            eligible = np.flatnonzero(reader.hashes != address)
            fixed, embedding = reader.query_vectors(mask)
            exact = dense_scores(reader, fixed, embedding)
            approx = approximate_scores(reader, fixed, embedding)
            max_error = float(np.max(np.abs(approx - exact)))
            assert max_error <= ERROR
            possible = possible_rows(approx, eligible)
            winners = eligible[exact[eligible] == exact[eligible].max()]
            assert len(winners) and np.isin(winners, possible).all()
            native = reader.read(source)
            record = projection(native["arms"]["open_learned"])
            assert dense_read(reader, source) == record
            actual, diagnostic = lookup.read_with_diagnostics(source)
            assert actual == record == lookup.read(source)
            assert actual["ref"] == reader.rows[winners[0]]["ref"]
            assert diagnostic["status"] == native["status"] and diagnostic["excluded"] == native["excluded"]
            assert diagnostic["retained"] == len(possible) and diagnostic["route"] in ("certified", "dense_ambiguous")
            rows.append(dict(id=row["id"], source_sha256=row["source"], canonical_sha256=address,
                             record_sha256=record_digest(actual), eligible=len(eligible), exact_ties=len(winners),
                             max_abs_error=max_error, **diagnostic))
            images.append((source,))
            vectors.append((fixed, embedding, eligible))

    gallery = benchmark({"dense_open": lambda *args: dense_index(reader, *args),
                         "lookup": lookup._select}, vectors)
    image_times = benchmark({"dense_open": lambda image: dense_read(reader, image),
                             "lookup": lookup.read, "native_multi_arm": reader.read}, images)
    cli = cold_cli(images[0][0], lookup.read(images[0][0]))
    paths = ("references/seal_lexical_lookup_protocol.md", "ilm/seal_lexical_lookup.py",
             "ilm/seal_gloss_reader.py", "ilm/seal_gloss.py", "scripts/lookup_seal.py",
             "scripts/read_seal_gloss.py", "scripts/replay_seal_lexical_lookup.py",
             "tests/test_seal_lexical_lookup.py")
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    counters = {name: (group / name).read_text().strip()
                for name in ("memory.max", "memory.peak", "memory.swap.max", "memory.swap.peak", "cpu.max")}
    return dict(model_sha256=MODEL_SHA, fit_roster_sha256=FIT_SHA, code={p: digest(ROOT / p) for p in paths},
                cpu=cpus, cpu_model=next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                                         if s.startswith("model name")), platform=platform.platform(),
                numpy=np.__version__, torch=str(torch.__version__), threadpools=info,
                cgroup=counters, process_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                native_state_load_seconds=load_seconds, gallery_guard_seconds=guard_seconds,
                gallery_rows=len(reader.rows), queries=len(rows), score_pairs=len(reader.rows) * len(rows),
                max_abs_error=max(r["max_abs_error"] for r in rows), fixed_error_bound=ERROR,
                routes=Counter(r["route"] for r in rows), gallery=gallery, image=image_times, cli=cli, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
