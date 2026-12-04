"""Freeze dictionary suggestions and paired native request timings on the earlier 522 lines."""

from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from ilm.tla_contextual_reader import encoded, file_sha
from ilm.tla_dictionary_reader import DictionaryReader
from ilm.tla_open_spelling import OpenReader
from scripts.etym import tla_open_form_data as data
from scripts.etym import tla_translation_data as native

ROOT = data.ROOT
MODEL = ROOT / "models/tla_dictionary_reader"
OLD = ROOT / "references/evidence/tla_open_form_reading"
OUT = ROOT / "references/evidence/tla_dictionary_reading"
PINS = {
    MODEL
    / "fit.json": "910d57af42db92c19325a638a5b50c2fb01627687fd149a91cdd39bf93921b51",
    OLD
    / "freeze.json": "fc389dc2794ae7b5c43eab3d8b4748dfc2c0e6e3ffe05d2f87ee96cbd4e9cab6",
    data.RECEIPT: "cd393c229a1e52a17036e8acdc2c1ca931c0ecedd5f4a39b6acb5f403e14dc24",
}


def freeze():
    pins = {}

    def bind(p, h):
        if file_sha(p) != h:
            raise ValueError(f"Changed input {p.name}")
        pins[str(p.relative_to(ROOT))] = h

    for p, h in PINS.items():
        bind(p, h)
    for p in (MODEL / "fit.json", OLD / "freeze.json"):
        obj = json.loads(p.read_bytes())
        for path, h in obj["bindings"].items():
            bind(ROOT / path, h)
        for fname, h in obj["files"].items():
            bind(p.parent / fname, h)
    for p in (
        Path(__file__),
        ROOT / "scripts/read_tla_dictionary.py",
        ROOT / "scripts/etym/tla_open_form_data.py",
    ):
        bind(p, file_sha(p))
    if OUT.exists():
        r = json.loads((OUT / "freeze.json").read_bytes())
        if r["bindings"] != pins or any(
            file_sha(OUT / k) != v for k, v in r["files"].items()
        ):
            raise ValueError("Existing release differs")
        return r
    start = perf_counter()
    dt = DictionaryReader.load(MODEL)
    full_load = perf_counter() - start
    start = perf_counter()
    baseline = OpenReader.load(MODEL.parent / "tla_open_spelling_reader")
    baseline_load = perf_counter() - start
    timing = []
    counts = {}
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        with ZipFile(stage / "pixels.zip", "w") as pixels:
            stored = set()

            def add(raw):
                key = native.H(raw)
                if key not in stored:
                    pixels.writestr(ZipInfo(key + ".png"), raw)
                    stored.add(key)
                return key

            for split in ("dev", "test"):
                name = split + ".emissions.jsonl.gz"
                summary = Counter()
                with (stage / name).open("wb") as dest, gzip.GzipFile(
                    filename="", mode="wb", fileobj=dest, mtime=0
                ) as stream:
                    for line, old in zip(
                        data.inputs(split), native.records(OLD / name), strict=True
                    ):
                        row = dict(
                            id=line.id,
                            component=line.component,
                            source=add(line.png),
                            words=[],
                        )
                        if any(row[k] != old[k] for k in ("id", "component", "source")):
                            raise ValueError("Prior source mismatch")
                        specs = (
                            ("full", dt.predict),
                            (
                                "baseline",
                                lambda png: baseline.predict(png, mode="nearest"),
                            ),
                        )
                        if len(timing) % 2:
                            specs = specs[::-1]
                        results = {}
                        times = dict(id=line.id, split=split, first=specs[0][0])
                        for mode, call in specs:
                            t = perf_counter()
                            results[mode] = call(line.png)
                            times[mode] = perf_counter() - t
                        timing.append(times)
                        for w, b, loc, prev in zip(
                            results["full"]["words"],
                            results["baseline"]["words"],
                            line.words,
                            old["words"],
                            strict=True,
                        ):
                            actual = w.pop("baseline_record")
                            if (
                                b != actual
                                or b != prev["arms"]["nearest"]
                                or w["known"] == loc.oov
                            ):
                                raise ValueError(
                                    "Changed previous baseline or known status"
                                )
                            if any(
                                w[k] != getattr(loc, k)
                                for k in (
                                    "position",
                                    "word",
                                    "start",
                                    "end",
                                    "form_sha256",
                                )
                            ):
                                raise ValueError("Focal address mismatch")
                            w.update(
                                id=loc.id,
                                focal_png=add(loc.png),
                                baseline_record_sha256=native.H(encoded(b)),
                            )
                            if (prev["id"], prev["focal_png"]) != (
                                w["id"],
                                w["focal_png"],
                            ):
                                raise ValueError("Previous focal image mismatch")
                            row["words"].append(w)
                            summary["words"] += 1
                            summary["oov"] += int(loc.oov)
                        summary["lines"] += 1
                        stream.write(encoded(row) + b"\n")
                counts[split] = dict(summary)
        cost = dict(
            full_load_seconds=full_load,
            baseline_load_seconds=baseline_load,
            totals={k: sum(r[k] for r in timing) for k in ("baseline", "full")},
            lines=timing,
        )
        (stage / "timing.json").write_bytes(encoded(cost) + b"\n")
        r = dict(
            bindings=pins,
            files={p.name: file_sha(p) for p in sorted(stage.iterdir())},
            counts=counts,
            unique_pngs=len(stored),
        )
        (stage / "freeze.json").write_bytes(encoded(r) + b"\n")
        stage.rename(OUT)
    return r


if __name__ == "__main__":
    release = freeze()
    print(file_sha(OUT / "freeze.json"), release["counts"])
