"""Replay certified dictionary queries on original FIT lines and dictionary images."""

from collections import Counter, defaultdict
from copy import copy
import gzip
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from rapidfuzz.distance import Levenshtein

from ilm.tla_contextual_reader import decode, encoded, form_key
from ilm.tla_dictionary_lookup import DictionaryLookup, unanimous_lemma
from ilm.tla_dictionary_reader import DictionaryReader
from scripts.etym import tla_word_reading_data as data


DIRECTORY = data.ROOT / "models/tla_dictionary_reader"
FIT_SHA = "910d57af42db92c19325a638a5b50c2fb01627687fd149a91cdd39bf93921b51"
OLD_SHA = "49a83535daab60e293403c3e4f2db2f96a48aba2c5600c9a9652bf4e8cfb75ef"
DATA_SHA = "9466bbdb227b04f5994ee58ad0483ec57300a173a04bdb953e3d880e5942e7e6"


def fit_images(baseline):
    seen = set()
    palette = data.train_palette()
    for line in data.train():
        if line.id in seen:
            continue
        focal = next((w for w in line.words if w.form_sha256 in baseline.spellings), None)
        if focal is None:
            continue
        seen.add(line.id)
        for requested in range(4):
            keys = focal.keys + (focal.keys[-1],) * requested
            while requested and form_key(keys) in baseline.spellings:
                keys += (keys[-1],)
            source = list(line.source)
            source[focal.word] = keys
            png = data.pack(source, palette) if requested else line.png
            assert data.read(png) == tuple(source)
            yield line.id, requested, focal.position, keys, png
        if len(seen) == 32:
            return


def dictionary_forms(reader, fit_labels):
    used = Counter()
    for i, (keys, labels) in enumerate(zip(reader.surface_forms, reader.form_lemmas, strict=True)):
        if form_key(keys) in reader.baseline.spellings:
            continue
        if len(labels) > 1:
            category = "multiple_raw_ids"
        else:
            category = "id_seen_in_fit" if labels[0] in fit_labels else "id_absent_from_fit"
        if used[category] < 8:
            assert data.read(reader.dictionary_png(i)) == (keys,)
            used[category] += 1
            yield category, i, keys
        if sum(used.values()) == 24:
            break


def verify_query(reader, index, originals, keys, train_distance):
    # Independent, uncapped comparison of raw sign-key sequences, including
    # forms the production cutoff and the independent screen omit.
    distances = [Levenshtein.distance(keys, row) for row in reader.surface_forms]
    best = min(distances)
    ties = tuple(i for i, v in enumerate(distances) if v == best and v < train_distance)
    wanted = (best if ties else None, ties)
    assert reader.lookup(keys, train_distance) == wanted
    result = index.query(keys, train_distance)
    assert (result.minimum, result.tied_forms) == wanted
    witnesses = []
    raw_ids = set()
    for i in ties:
        form = reader.surface_forms[i]
        records = originals[form]
        assert data.read(reader.dictionary_png(i)) == (form,)
        assert records == reader.entries[i]
        labels = {rec["lemma_id"] for rec in records}
        assert tuple(sorted(labels)) == reader.form_lemmas[i]
        raw_ids.update(labels)
        witnesses.append([i, records])
    single = next(iter(raw_ids)) if len(raw_ids) == 1 else None
    assert unanimous_lemma(ties, reader.form_lemmas) == single
    return dict(
        query=form_key(keys),
        fit_distance=train_distance,
        global_dictionary_distance=best,
        strict_minimum=result.minimum,
        tied_indices=list(ties),
        raw_ids=sorted(raw_ids),
        unanimous=single,
        witnesses=sum(len(records) for _, records in witnesses),
        witness_sha256=data.H(encoded(witnesses)),
        route=result.route,
        indexed_distance_evaluations=result.distance_evaluations,
        native_distance_evaluations=len(distances) if train_distance > 1 and best > 0 else 0,
    )


def compare_native(reader, mirror, images, index, originals):
    rows = []
    for line, requested, pos, keys, png in images:
        a, b = reader.predict(png), mirror.predict(png)
        assert encoded(a) == encoded(b)
        old = reader.baseline.base.predict(png, "context")["words"]
        known = 0
        for word, initial in zip(a["words"], old, strict=True):
            if word["known"]:
                assert word["baseline_record"] == initial and word["full"] == word["baseline"]
                known += 1
        assert known == len(old) - bool(requested)
        word = a["words"][pos]
        assert tuple(decode(png)[pos][3]) == keys
        td = reader.baseline.nearest(keys)[1]["distance"]
        assert td == word["train_distance"]
        result = verify_query(reader, index, originals, keys, td)
        assert result["tied_indices"] == word["witness_indices"]
        assert result["raw_ids"] == word["tied_lemmas"]
        expected = result["unanimous"] if result["unanimous"] is not None else word["baseline"]
        assert expected == word["full"]
        rows.append(dict(line=line, requested=requested, position=pos, png_sha256=data.H(png),
                         native_result_sha256=data.H(encoded(a)), known_records=known, **result))
    return rows


def run():
    affinity = sorted(os.sched_getaffinity(0))
    assert len(affinity) == 1, "pin this comparison to one CPU"
    assert data.file_hash(DIRECTORY / "fit.json") == FIT_SHA
    assert data.file_hash(DIRECTORY.parent / "tla_open_spelling_reader/fit.json") == OLD_SHA
    assert data.file_hash(data.RECEIPT) == DATA_SHA
    reader = DictionaryReader.load(DIRECTORY)
    start = perf_counter()
    index = DictionaryLookup.from_reader(reader)
    index_time = perf_counter() - start
    mirror = copy(reader)
    mirror.lookup = index.lookup
    with gzip.open(DIRECTORY / "dictionary.json.gz", "rt") as stream:
        originals = defaultdict(list)
        for record in json.load(stream):
            originals[tuple(record["keys"])].append(record["entry"])
    images = list(fit_images(reader.baseline))
    assert len(images) == 128 and len({x[0] for x in images}) == 32
    native = compare_native(reader, mirror, images, index, originals)
    dictionary = []
    fit_labels = {a[0] for a in reader.baseline.analyses}
    for category, i, form in dictionary_forms(reader, fit_labels):
        for extra in (0, 1):
            keys = form + (form[-1],) * extra
            td = reader.baseline.nearest(keys)[1]["distance"]
            dictionary.append(dict(category=category, dictionary_index=i, added=extra,
                                   **verify_query(reader, index, originals, keys, td)))
    times = {"exhaustive": [], "indexed": []}
    methods = {"exhaustive": reader.predict, "indexed": mirror.predict}
    for epoch in range(6):
        for name in (times if epoch % 2 == 0 else reversed(times)):
            start = perf_counter()
            for *_, png in images:
                methods[name](png)
            times[name].append(perf_counter() - start)
    medians = {k: median(v) for k, v in times.items()}
    return dict(
        fit_sha256=FIT_SHA, baseline_sha256=OLD_SHA, data_sha256=DATA_SHA,
        protocol_sha256=data.file_hash(data.ROOT / "references/tla_dictionary_lookup_certificate_protocol.md"),
        index_sha256=data.file_hash(data.ROOT / "ilm/tla_dictionary_lookup.py"),
        reference_sha256=data.file_hash(data.ROOT / "ilm/tla_dictionary_reader.py"),
        replay_sha256=data.file_hash(Path(__file__)), cpu=affinity,
        dictionary_forms=len(reader.surface_forms), dictionary_witnesses=sum(map(len, reader.entries)),
        dictionary_signs=len(reader.signs), index_build_seconds=index_time,
        warm_128_png_seconds=times, median_seconds=medians,
        median_ratio_indexed_over_exhaustive=medians["indexed"] / medians["exhaustive"],
        equal_all_native_records=True, equal_all_threshold_ties_and_witnesses=True,
        retained_known_records=sum(x["known_records"] for x in native),
        lookups={name: dict(
            queries=len(rows), routes=Counter(r["route"] for r in rows),
            native_distance_evaluations=sum(r["native_distance_evaluations"] for r in rows),
            indexed_distance_evaluations=sum(r["indexed_distance_evaluations"] for r in rows),
        ) for name, rows in (("fit_focals", native), ("dictionary", dictionary))},
        fit_focals=native, dictionary_probes=dictionary,
    )


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
