"""Exact parity and warm single-core comparison on 32 registered modified FIT lines."""

import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from ilm.tla_contextual_reader import decode, form_key
from ilm.tla_open_spelling import OpenReader
from ilm.tla_sparse_spelling import SparseOpenReader
from scripts.etym import tla_word_reading_data as data


def cases(reader):
    palette = data.train_palette()
    seen = set()
    for line in data.train():
        if line.id in seen:
            continue
        for i, focal in enumerate(line.words):
            if focal.form_sha256 not in reader.spellings:
                continue
            new = list(line.source)
            extended = tuple(new[focal.word])
            while form_key(extended) in reader.spellings:
                extended += (extended[-1],)
            new[focal.word] = extended
            png = data.pack(new, palette)
            assert data.read(png) == tuple(new)
            yield line, i, png, len(extended) - len(focal.keys)
            seen.add(line.id)
            break
        if len(seen) == 32:
            return


def dense_mass(reader, words, pos):
    levels, neighbors = reader.features(words, pos)
    c = reader.smooth(reader.prior, neighbors, 16)
    p = reader.prior
    for views in levels:
        p = reader.smooth(p, views, 8)
    return p * np.sqrt(c / reader.prior)


def run():
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Pin the replay to one host CPU")
    directory = data.ROOT / "models/tla_open_spelling_reader"
    fit_sha = data.file_hash(directory / "fit.json")
    assert fit_sha == "49a83535daab60e293403c3e4f2db2f96a48aba2c5600c9a9652bf4e8cfb75ef"
    reader = OpenReader.load(directory)
    start = time.perf_counter()
    side = SparseOpenReader(reader)
    index_seconds = time.perf_counter() - start
    cohort = list(cases(reader))
    assert len(cohort) == len({line.id for line, _, _, _ in cohort}) == 32
    rows = []
    for line, i, png, added in cohort:
        words = [loc[3] for loc in decode(png)]
        old = reader.base.predict(png, "context")["words"]
        assert [pos for pos, r in enumerate(old) if r["status"] == "unknown_form"] == [
            i
        ]
        joined = side.join(words, i)
        dense = dense_mass(reader, words, i)
        prob, norm = side.probabilities(joined)
        exhaustive = reader.distributions(words, i)["ordered"][0]
        assert norm == dense.sum() and np.array_equal(prob, exhaustive)
        compact = joined.class_mass[side.classes]
        compact[joined.active] = joined.active_mass
        assert np.array_equal(compact, dense)
        got, proof = side.open_word(old[i], words, i)
        full = reader.predict(png)
        assert got == full["words"][i] and side.predict(png) == full
        rows.append(
            dict(
                id=line.id,
                position=i,
                duplicated=added,
                source_sha256=line.png_sha256,
                query_sha256=data.H(png),
                known_records=len(words) - 1,
                **proof,
            )
        )
    # Both models, views and the OS are warm. Alternate execution order by pass.
    times = {"dense": [], "sparse": []}
    funcs = {"dense": reader.predict, "sparse": side.predict}
    for epoch in range(10):
        order = ("dense", "sparse") if epoch % 2 == 0 else ("sparse", "dense")
        for name in order:
            before = time.perf_counter_ns()
            for _, _, png, _ in cohort:
                funcs[name](png)
            times[name].append((time.perf_counter_ns() - before) * 1e-9)
    med = {k: statistics.median(v) for k, v in times.items()}
    return dict(
        fit_sha256=fit_sha,
        data_sha256=data.file_hash(data.RECEIPT),
        protocol_sha256=data.file_hash(
            data.ROOT / "references/tla_open_spelling_certificate_protocol.md"
        ),
        sparse_sha256=data.file_hash(data.ROOT / "ilm/tla_sparse_spelling.py"),
        replay_sha256=data.file_hash(Path(__file__)),
        tuple_count=len(reader.frequency),
        frequency_classes=len(side.counts),
        known_records=sum(r["known_records"] for r in rows),
        exact_full_vector_queries=len(rows),
        equal_native_records=True,
        additional_index_seconds=index_seconds,
        cpu=sorted(os.sched_getaffinity(0)),
        warm_32_png_seconds=times,
        median_seconds=med,
        median_sparse_over_dense=med["sparse"] / med["dense"],
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
