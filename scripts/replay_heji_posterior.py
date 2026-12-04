"""Audit the actual directed sign reader on original FIT facsimile and rubbing lines."""

import argparse
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import scipy
from scipy.sparse import csr_matrix, load_npz
import torch

from ilm.oracle_account_reader import Language, Reader, cells_from_png
from scripts.etym import oracle_account_data as data
from scripts.heji_posterior_reference import dense_from_edges, dense_posterior, dense_trace, pair_checks


ROOT = data.ROOT
MODEL = ROOT / "models/oracle_account_reader"
PREPARATION = data.PUBLIC / "preparation.json"
PREP_SHA = "df50499c1340fa139cd1c91455e06ca368963a0cf8d232071b3582e8f3f0896e"
ROSTER_SHA = "4e5c3e55703263c230ff5b0c5d70af1ed8a9bb22aefac3d578dc5653a0249166"
TOL = 1e-10


def h(raw):
    return sha256(raw).hexdigest()


def probability_hash(a):
    return h(a.astype("<f8", copy=False).tobytes())


def original_counts():
    freq, edges, seen = Counter(), Counter(), set()

    def lines():
        for record in data.roster("fit"):
            assert record["split"] == "fit" and record["id"] not in seen
            seen.add(record["id"])
            labels = [x[0] for x in record["labels"]]
            freq.update(x for x, c in zip(labels, record["cells"], strict=True)
                        if x and any(c[v] for v in data.VIEWS))
            edges.update((a, b) for a, b in zip(labels, labels[1:]) if a and b)
            if labels:
                yield record

    cohort = nsmallest(32, lines(), key=lambda r: r["id"].encode())
    labels = sorted(freq, key=str.encode)
    idx = {s: i for i, s in enumerate(labels)}
    triples = [(idx[a], idx[b], n) for (a, b), n in edges.items() if a in idx and b in idx]
    row, col, n = np.array(sorted(triples), dtype=np.int64).T
    return cohort, labels, np.array([freq[s] for s in labels], dtype=np.int64), row, col, n


def sparse_storage(language):
    arrays = [language.prior, language.backoff]
    for matrix in (language.observed, language.incoming):
        arrays.extend([matrix.data, matrix.indices, matrix.indptr])
    return sum(a.nbytes for a in arrays)


def proc_memory():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, raw = line.partition(":")
        if key in {"VmRSS", "VmHWM"}:
            fields[key] = int(raw.split()[0]) * 1024
    return fields


def memory_worker(method, cache):
    with np.load(cache, allow_pickle=False) as arrays:
        freq, row, col, counts, q, starts = (arrays[k] for k in ("freq", "row", "col", "counts", "optical", "starts"))
    prior = freq / freq.sum()
    baseline = proc_memory()
    if method == "sparse":
        language = Language(freq, csr_matrix((counts, (row, col)), shape=(len(freq), len(freq))))
        predict = language.posterior
        storage = sparse_storage(language)
    else:
        transition = dense_from_edges(prior, row, col, counts)
        predict = lambda a: dense_posterior(transition, prior, a)
        storage = transition.nbytes + prior.nbytes
    after_build = proc_memory()
    checksum = sha256()
    for a, b in zip(starts, starts[1:]):
        checksum.update(predict(q[a:b]).argmax(axis=1).astype("<i8").tobytes())
    return dict(baseline=baseline, after_build=after_build, after_execution=proc_memory(),
                state_array_bytes=storage, decisions_sha256=checksum.hexdigest())


def raw_partition_error(language, evidence, trace):
    # On the registered short lines all unscaled prefix/suffix masses are finite.
    left = [language.prior * evidence[0]]
    for e in evidence[1:]:
        prev = left[-1]
        left.append(e * (language.incoming @ prev + language.prior * (language.backoff @ prev)))
    z = left[-1].sum()
    assert np.isfinite(z) and z > 0
    right = np.ones_like(language.prior)
    maximum = 0.0
    for i in reversed(range(len(left))):
        maximum = max(maximum, abs(float(left[i] @ right / z) - 1))
        future = evidence[i] * right
        right = language.observed @ future + language.backoff * (language.prior @ future)
    return abs(float(np.log(z)) - trace.log_partition), maximum


def dense_bag(transition, prior, q, png):
    keys = [sha256(cell.tobytes()).digest() for cell in cells_from_png(png)]
    order = np.array(sorted(range(len(q)), key=keys.__getitem__))
    reordered = dense_posterior(transition, prior, q[order])
    out = np.empty_like(q)
    idx = [keys[j] for j in order]
    for i in range(len(q)):
        if i == 0 or idx[i] != idx[i-1]:
            j = i + 1
            while j < len(q) and idx[j] == idx[i]:
                j += 1
            out[order[i:j]] = reordered[i:j].mean(axis=0)
    return out


def max_error(a, b):
    return float(np.max(np.abs(a - b), initial=0))


def inspect_view(reader, transition, prior, line, view):
    png = data.strip(line, view)
    assert h(png) == line["sources"][view]
    produced = reader.analyze(png, view)
    q = reader.optical(png, view)
    np.testing.assert_array_equal(q, produced["optical"])
    missing = np.array([not c[view] for c in line["cells"]])
    assert np.array_equal(missing, np.ptp(cells_from_png(png), axis=(1, 2)) == 0)
    assert np.all(q[missing] == prior) and max_error(q.sum(axis=1), 1) < TOL
    e = q / prior
    trace = dense_trace(transition, prior, e)
    got = produced["context"]
    np.testing.assert_array_equal(got, reader.language.posterior(q))
    reverse = dense_trace(transition, prior, e[::-1])
    independent = dict(context=trace.posterior, reverse=reverse.posterior[::-1], bag=dense_bag(transition, prior, q, png))
    errors, disagreements = {}, {}
    for method, ref in independent.items():
        errors[method] = max_error(produced[method], ref)
        disagreements[method] = int(np.count_nonzero(produced[method].argmax(1) != ref.argmax(1)))
    comparable = dense_posterior(transition, prior, q)
    errors["timed_dense"] = max_error(comparable, got)
    disagreements["timed_dense"] = int(np.count_nonzero(comparable.argmax(1) != got.argmax(1)))
    dz, cut_error = raw_partition_error(reader.language, e, trace)
    pair = None
    if len(e) >= 2:
        cut = (len(e) - 2) // 2
        pair = dict(cut=cut, **pair_checks(transition, e, trace, cut, site_target=got))
    peak = max([*errors.values(), dz, cut_error, max_error(got.sum(axis=1), 1)])
    if pair is not None:
        peak = max(peak, *(v for k, v in pair.items() if k != "cut"))
    return q, dict(id=line["id"], view=view, sites=len(e), missing=int(missing.sum()),
                   passed=peak < TOL and not any(disagreements.values()),
                   png_sha256=h(png), optical_sha256=probability_hash(q),
                   compiled_sha256=probability_hash(got), dense_sha256=probability_hash(trace.posterior),
                   probability_errors=errors, map_disagreements=disagreements,
                   max_row_sum_error=max_error(got.sum(axis=1), 1), log_partition=trace.log_partition,
                   reversed_log_partition=reverse.log_partition, raw_log_partition_error=dz,
                   relative_cut_partition_error=cut_error, adjacent_pair=pair,
                   reversal_changed_sites=int(np.count_nonzero(got.argmax(1) != produced["reverse"].argmax(1))))


def run(model_sha):
    assert data.hash_file(PREPARATION) == PREP_SHA and data.hash_file(data.PUBLIC / "fit.jsonl.gz") == ROSTER_SHA
    assert data.hash_file(MODEL / "fit.json") == model_sha
    pins = json.loads((MODEL / "fit.json").read_bytes())["bindings"]
    for path in (PREPARATION, data.PUBLIC / "fit.jsonl.gz", ROOT / "ilm/oracle_account_reader.py"):
        assert pins[path.relative_to(ROOT).as_posix()] == data.hash_file(path)
    reader = Reader.load(MODEL)
    lines, labels, freq, row, col, counts = original_counts()
    assert len(lines) == 32 and list(reader.labels) == labels
    prior = freq / freq.sum()
    np.testing.assert_array_equal(prior, reader.language.prior)
    raw = csr_matrix((counts, (row, col)), shape=(len(freq), len(freq)))
    assert (raw != load_npz(MODEL / "transitions.npz")).nnz == 0
    rebuilt = Language(freq, raw)
    np.testing.assert_array_equal(rebuilt.backoff, reader.language.backoff)
    assert (rebuilt.observed != reader.language.observed).nnz == 0
    assert (rebuilt.incoming != reader.language.incoming).nnz == 0
    start = perf_counter()
    transition = dense_from_edges(prior, row, col, counts)
    dense_build = perf_counter() - start
    start = perf_counter()
    sparse_copy = Language(freq, raw)
    sparse_build = perf_counter() - start
    del sparse_copy
    assert max_error(transition.sum(axis=1), 1) < TOL
    vectors, rows = [], []
    for line in lines:
        for view in data.VIEWS:
            q, result = inspect_view(reader, transition, prior, line, view)
            vectors.append(q)
            rows.append(result)

    methods = {"sparse": reader.language.posterior, "dense": lambda q: dense_posterior(transition, prior, q)}
    times = {k: [] for k in methods}
    for epoch in range(3):
        for name in (methods if epoch % 2 == 0 else reversed(methods)):
            start = perf_counter()
            for q in vectors:
                methods[name](q)
            times[name].append(perf_counter() - start)

    with TemporaryDirectory(prefix="heji-fit-posterior-") as tmp:
        cache = Path(tmp) / "evidence.npz"
        np.savez(cache, freq=freq, row=row, col=col, counts=counts, optical=np.concatenate(vectors),
                 starts=np.cumsum([0, *[len(x) for x in vectors]]))
        memory = {}
        for method in methods:
            worker = subprocess.run([sys.executable, "-m", "scripts.replay_heji_posterior",
                                     "--memory-method", method, "--cache", str(cache)],
                                    check=True, capture_output=True, text=True)
            memory[method] = json.loads(worker.stdout)
        memory_match = memory["dense"]["decisions_sha256"] == memory["sparse"]["decisions_sha256"]
    return dict(model_sha256=model_sha, preparation_sha256=PREP_SHA, fit_sha256=ROSTER_SHA,
                production_sha256=data.hash_file(ROOT/"ilm/oracle_account_reader.py"),
                protocol_sha256=data.hash_file(ROOT/"references/heji_sequence_posterior_audit_protocol.md"),
                replay_sha256=data.hash_file(Path(__file__)),
                dense_reference_sha256=data.hash_file(ROOT/"scripts/heji_posterior_reference.py"),
                numpy=np.__version__, scipy=scipy.__version__, cpu=sorted(os.sched_getaffinity(0)),
                labels=len(freq), fit_labelled_presentations=int(freq.sum()),
                directed_edges=raw.nnz, directed_observations=int(counts.sum()),
                rows_without_successor=int(np.count_nonzero(np.diff(raw.indptr)==0)),
                dense_row_sum_error=max_error(transition.sum(axis=1), 1), tolerance=TOL,
                setup_seconds=dict(dense_from_edges=dense_build, sparse_from_csr=sparse_build),
                warm_seconds=times, median_seconds={k: median(v) for k,v in times.items()},
                fresh_process_memory=memory, memory_decisions_match=memory_match,
                all_pass=all(r["passed"] for r in rows) and memory_match, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-sha")
    parser.add_argument("--memory-method", choices=("dense", "sparse"))
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Pin the audit to one CPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = memory_worker(args.memory_method, args.cache) if args.memory_method else run(args.model_sha)
    print(json.dumps(result, indent=2, allow_nan=False))
