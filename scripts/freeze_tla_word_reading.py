"""Freeze the native full-line, focal-word and same-spelling exchange readings."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from scripts.etym import tla_word_reading_data as data

ROOT = data.ROOT
PANEL = ROOT / "references/evidence/tla_word_reading_assessment"
MODEL = ROOT / "models/tla_contextual_reader"
PUBLIC = ROOT / "references/evidence/tla_word_reading"
MODES = ("context", "focal", "majority")
ADDRESS = ("position", "word", "start", "end", "form_sha256")


def digest(path):
    return data.file_hash(path)


def load(path):
    return json.loads(path.read_bytes())


def encoded(x):
    return json.dumps(
        x, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def content(word):
    return {k: v for k, v in word.items() if k not in ADDRESS}


def bind(preparation, roster, fit):
    out = {}

    def add(path, expected=None):
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Changed {path.name}")
        out[str(path.resolve().relative_to(ROOT))] = actual

    add(data.RECEIPT, preparation)
    for name, h in load(data.RECEIPT)["files"].items():
        if (data.PUBLIC / name).is_file():
            add(data.PUBLIC / name, h)
    add(PANEL / "reservation.json", roster)
    for n in ("fit.ids.jsonl.gz", "held.sources.jsonl.gz"):
        add(PANEL / n)
    add(MODEL / "fit.json", fit)
    fitted = load(MODEL / "fit.json")
    for name, h in fitted["files"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected model filename")
        add(MODEL / name, h)
    for name, h in fitted["bindings"].items():
        add(ROOT / name, h)
    if pins_missing := {preparation, roster} - set(fitted["bindings"].values()):
        raise ValueError(f"Fit omitted signed enrollments: {len(pins_missing)}")
    for path in (
        Path(__file__),
        Path(data.__file__),
        data.PROTOCOL,
        ROOT / "references/tla_word_reading_assessment_protocol.md",
        ROOT / "references/tla_word_reading_release_protocol.md",
        ROOT / "ilm/visual_lm/tla_contextual_reader.py",
        ROOT / "scripts/read_tla_words.py",
    ):
        add(path)
    return out


def note_exchange(lines):
    words = {w["id"]: (r, w) for r in lines for w in r["words"]}
    if len(words) != sum(len(r["words"]) for r in lines):
        raise ValueError("Duplicate word address")
    for r in lines:
        for w in r["words"]:
            donor = w["donor_id"]
            if donor is None:
                w["arms"]["exchanged"] = None
                continue
            other, word = words[donor]
            if (
                other["source"] == r["source"]
                or word["focal_png"] != w["focal_png"]
                or w["donor_position"] != word["position"]
            ):
                raise ValueError(
                    "A donor needs identical word pixels in a different pictured line"
                )
            w["arms"]["exchanged"] = word["arms"]["context"]


def freeze(args):
    from ilm.visual_lm.tla_contextual_reader import Reader

    pins = bind(args.preparation_sha256, args.roster_sha256, args.fit_sha256)
    if PUBLIC.exists():
        previous = load(PUBLIC / "freeze.json")
        if previous["bindings"] != pins or any(
            digest(PUBLIC / n) != h for n, h in previous["files"].items()
        ):
            raise ValueError("Release already exists with different bindings")
        return digest(PUBLIC / "freeze.json")
    reader = Reader.load(MODEL)
    isolated = {}
    rows = []
    times = {m: 0.0 for m in MODES}
    with TemporaryDirectory(dir=PUBLIC.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        with ZipFile(stage / "pixels.zip", "w") as z:
            addresses = set()

            def image(raw):
                h = sha256(raw).hexdigest()
                if h not in addresses:
                    z.writestr(ZipInfo(h + ".png"), raw)
                    addresses.add(h)
                return h

            for r, line in zip(
                data.records(PANEL / "held.sources.jsonl.gz"),
                data.inputs(),
                strict=True,
            ):
                h = image(line.png)
                if (r["id"], r["component"], r["png_sha256"]) != (
                    line.id,
                    line.component,
                    h,
                ) or data.read(line.png) != line.source:
                    raise ValueError("Line differs from both source projections")
                answers = {}
                for m in MODES:
                    start = perf_counter()
                    a = reader.predict(line.png, mode=m)
                    times[m] += perf_counter() - start
                    if (
                        a["source_sha256"] != h
                        or a["mode"] != m
                        or len(a["words"]) != len(line.words)
                    ):
                        raise ValueError("Wrong line read")
                    answers[m] = a["words"]
                ws = []
                for w, v in zip(line.words, r["words"], strict=True):
                    focal = image(w.png)
                    if data.read(w.png) != (w.keys,) or w.id != v["id"]:
                        raise ValueError("Wrong crop")
                    item = {
                        k: v[k] for k in (*ADDRESS, "id", "donor_id", "donor_position")
                    }
                    if any(item[k] != getattr(w, k) for k in ADDRESS):
                        raise ValueError("Source projections disagree about crop")
                    arms = {m: answers[m][w.position] for m in MODES}
                    for m, a in arms.items():
                        if any(a[k] != item[k] for k in ADDRESS):
                            raise ValueError("Prediction and image addresses differ")
                        if m == "context":
                            continue
                        key = (focal, m)
                        if key not in isolated:
                            probe = reader.predict(w.png, mode=m)["words"]
                            if len(probe) != 1:
                                raise ValueError("Invalid isolated response")
                            isolated[key] = content(probe[0])
                        if content(a) != isolated[key]:
                            raise ValueError(
                                "Focal baseline depends on surrounding ink"
                            )
                    ws.append(dict(**item, focal_png=focal, arms=arms))
                rows.append(
                    dict(id=line.id, component=line.component, source=h, words=ws)
                )
        note_exchange(rows)
        ledger = stage / "emissions.jsonl.gz"
        ledger.write_bytes(
            gzip.compress(b"".join(encoded(r) + b"\n" for r in rows), mtime=0)
        )
        files = {p.name: digest(p) for p in stage.iterdir()}
        seal = dict(
            files=files,
            bindings=pins,
            source_lines=len(rows),
            positions=sum(len(r["words"]) for r in rows),
            unique_pngs=len(addresses),
            seconds_per_mode=times,
        )
        (stage / "freeze.json").write_bytes(encoded(seal) + b"\n")
        stage.rename(PUBLIC)
    return digest(PUBLIC / "freeze.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("preparation", "roster", "fit"):
        p.add_argument("--" + n + "-sha256", required=True)
    print(freeze(p.parse_args()))
