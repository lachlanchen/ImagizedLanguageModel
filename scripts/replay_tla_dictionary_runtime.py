"""Verify exact lookup against every native release word and time three paired traversals."""

import gzip
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ilm.tla_contextual_reader import encoded, file_sha, decode
from ilm.tla_dictionary_reader import DictionaryReader
from ilm.tla_indexed_dictionary_reader import IndexedDictionaryReader
from scripts.etym import tla_translation_data as native
from scripts.freeze_tla_dictionary_reading import ROOT, OUT as NATIVE, MODEL

OUT = ROOT / "references/evidence/tla_dictionary_lookup_runtime"
PIN = "0541feb26bf7d90ea571d95103905f966866c8d401efd13828a492ec2ba8bae9"


def run():
    if file_sha(NATIVE / "freeze.json") != PIN:
        raise ValueError("Changed original release")
    seal = json.loads((NATIVE / "freeze.json").read_bytes())
    for p, h in seal["bindings"].items():
        if file_sha(ROOT / p) != h:
            raise ValueError("Changed bound file " + p)
    for p, h in seal["files"].items():
        if file_sha(NATIVE / p) != h:
            raise ValueError("Changed archive " + p)
    bindings = {
        str(p.relative_to(ROOT)): file_sha(p)
        for p in (
            NATIVE / "freeze.json",
            Path(__file__),
            ROOT / "ilm/tla_dictionary_lookup.py",
            ROOT / "ilm/tla_indexed_dictionary_reader.py",
            ROOT / "scripts/read_indexed_tla_dictionary.py",
            ROOT / "references/tla_dictionary_lookup_runtime_protocol.md",
        )
    }
    if OUT.exists():
        r = json.loads((OUT / "result.json").read_bytes())
        if (
            bindings != r["bindings"]
            or file_sha(OUT / "times.jsonl.gz") != r["times_sha256"]
        ):
            raise ValueError("Existing timing release differs")
        return r
    start = perf_counter()
    dense = DictionaryReader.load(MODEL)
    dense_load = perf_counter() - start
    start = perf_counter()
    indexed = IndexedDictionaryReader.load(MODEL)
    indexed_load = perf_counter() - start
    if (
        dense.entries != indexed.entries
        or dense.surface_forms != indexed.surface_forms
        or dense.palette != indexed.palette
    ):
        raise ValueError("Changed spelling inventory or witness table")
    cases = []
    n_words = 0
    with ZipFile(NATIVE / "pixels.zip") as z:
        for split in ("dev", "test"):
            for row in native.records(NATIVE / (split + ".emissions.jsonl.gz")):
                raw = z.read(row["source"] + ".png")
                if native.H(raw) != row["source"]:
                    raise ValueError("Wrong line PNG")
                a = dense.predict(raw)
                b = indexed.predict(raw)
                if a != b or a["source_sha256"] != row["source"]:
                    raise ValueError("Different complete indexed prediction")
                for word, decl in zip(a["words"], row["words"], strict=True):
                    record = word.pop("baseline_record")
                    if native.H(encoded(record)) != decl[
                        "baseline_record_sha256"
                    ] or any(word[k] != decl[k] for k in word):
                        raise ValueError("Frozen reading differs")
                    focal = z.read(decl["focal_png"] + ".png")
                    if (
                        native.H(focal) != decl["focal_png"]
                        or native.H(encoded(decode(focal)[0][3])) != decl["form_sha256"]
                    ):
                        raise ValueError("Changed focal image")
                    n_words += 1
                cases.append((split, row["id"], raw))
    rows = []
    totals = []
    methods = [("dense", dense.predict), ("indexed", indexed.predict)]
    for sweep in range(3):
        elapsed = dict(dense=0.0, indexed=0.0)
        for i, (split, line, raw) in enumerate(cases):
            order = methods if (i + sweep) % 2 == 0 else methods[::-1]
            entry = dict(sweep=sweep, split=split, id=line, first=order[0][0])
            for k, fn in order:
                t = perf_counter()
                fn(raw)
                entry[k] = perf_counter() - t
                elapsed[k] += entry[k]
            rows.append(entry)
        totals.append(elapsed)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "receipt"
        stage.mkdir()
        ledger = stage / "times.jsonl.gz"
        ledger.write_bytes(
            gzip.compress(b"".join(encoded(r) + b"\n" for r in rows), mtime=0)
        )
        result = dict(
            bindings=bindings,
            times_sha256=file_sha(ledger),
            sources=len(cases),
            complete_records=n_words,
            restore_seconds=dict(dense=dense_load, indexed=indexed_load),
            index_build_seconds=indexed.index_build_seconds,
            traversals=totals,
            median_seconds={
                k: median(t[k] for t in totals) for k in ("dense", "indexed")
            },
        )
        (stage / "result.json").write_bytes(encoded(result) + b"\n")
        stage.rename(OUT)
    return result


if __name__ == "__main__":
    r = run()
    print(r["complete_records"], r["traversals"], r["median_seconds"])
