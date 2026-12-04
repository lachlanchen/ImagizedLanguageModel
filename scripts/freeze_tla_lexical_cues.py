"""Measure glossary changes on new source images and freeze inputs for translation."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from ilm.tla_contextual_reader import Reader
from scripts import tla_lexical_cues as cues
from scripts.etym import tla_translation_data as original
from scripts.freeze_tla_translation import check_result, read_json

ROOT = original.ROOT
OUT = ROOT / "references/evidence/tla_lexical_cue_release"
PROTOCOL = ROOT / "references/tla_lexical_cue_translation_protocol.md"
READER = ROOT / "models/tla_contextual_reader"
READER_SHA = "7e435e4be1ff6fb000996fbe4e3bcdd15ff540f5ed1e95d86afc6d71127bc1fb"
RETRIEVER = ROOT / "models/tla_analogical_writer"
RETRIEVER_SHA = "0a0bafd1587dc2076e6ee7980bb81c35f3c97009ea920fed9284b518fa2d76c6"
SPLITS = ("dev", "test")
SIZE = 16


def bind(pins, path, expected=None):
    h = original.file_hash(path)
    if expected is not None and h != expected:
        raise ValueError(f"Changed input {path.name}")
    pins[str(path.resolve().relative_to(ROOT))] = h


def bind_model(pins, model, fit_sha, dependencies):
    fit = model / "fit.json"
    bind(pins, fit, fit_sha)
    info = read_json(fit)
    for name, expected in info["files"].items():
        bind(pins, model / name, expected)
    for name, expected in info[dependencies].items():
        bind(pins, ROOT / name, expected)


def measure(reader, src):
    source = sha256(src.png).hexdigest()
    answers = {}
    for mode in ("context", "focal"):
        prediction = reader.predict(src.png, mode)
        if prediction["source_sha256"] != source or prediction["mode"] != mode:
            raise ValueError("Prediction source mismatch")
        answers[mode] = prediction["words"]
    context, focal = (cues.visible(answers[m]) for m in ("context", "focal"))
    words = []
    for c, f in zip(answers["context"], answers["focal"], strict=True):
        address = {k: c[k] for k in ("word", "position", "start", "end", "form_sha256")}
        if any(f[k] != v for k, v in address.items()):
            raise ValueError("Word locations differ")
        words.append(
            dict(
                **address,
                context=c["predicted"]["lemma_id"],
                focal=f["predicted"]["lemma_id"],
                context_wording=cues.wordings(c),
                focal_wording=cues.wordings(f),
            )
        )
    return dict(
        id=src.id,
        component=src.component,
        corpus=src.corpus,
        source=source,
        context=context,
        focal=focal,
        changed=context != focal,
        words=words,
    )


def counts(rows):
    totals = Counter()
    changed_components = set()
    for row in rows:
        if row["changed"]:
            totals["changed_sources"] += 1
            changed_components.add(row["component"])
        for w in row["words"]:
            c, f = w["context_wording"], w["focal_wording"]
            totals.update(
                dict(
                    words=1,
                    different_ids=int(w["context"] != w["focal"]),
                    different_wordings=int(c != f),
                    context_only_wording=int(bool(c) and not f),
                    focal_only_wording=int(bool(f) and not c),
                    context_has_wording=int(bool(c)),
                    focal_has_wording=int(bool(f)),
                )
            )
    return dict(
        sources=len(rows),
        components=len({r["component"] for r in rows}),
        changed_components=len(changed_components),
        changed_sources=totals.pop("changed_sources", 0),
        **totals,
    )


def rank(*parts):
    return sha256(original.dump(parts)).digest()


def panel(split, rows, size=SIZE):
    groups = defaultdict(list)
    for row in rows:
        if row["changed"]:
            groups[row["component"]].append(row)
    order = sorted(groups, key=lambda c: (rank("tla-cue-component-v1", split, c), c))
    chosen = []
    for c in order[:size]:
        row = min(
            groups[c],
            key=lambda r: (rank("tla-cue-source-v1", split, c, r["id"]), r["id"]),
        )
        chosen.append(row)
    if len(chosen) < size:
        return []
    out = []
    for i, r in enumerate(chosen):
        donor = chosen[(i + 1) % len(chosen)]
        out.append(
            dict(
                id=r["id"],
                component=r["component"],
                source=r["source"],
                split=split,
                donor_id=donor["id"],
                cues=dict(
                    context=r["context"],
                    focal=r["focal"],
                    exchanged=donor["context"],
                    none=[],
                ),
            )
        )
    return out


def save(path, obj):
    path.write_bytes(original.dump(obj) + b"\n")


def nearest(stage, cases, sources, writer, training, surfaces, split):
    prefix = "" if split == "dev" else "test_"
    rows = []
    added = set()
    with ZipFile(stage / (prefix + "pixels.zip"), "w") as z:
        for case in cases:
            src = sources[case["id"]]
            start = perf_counter()
            answer = writer.predict(src.png, mode="retrieval")
            elapsed = perf_counter() - start
            template = check_result(answer, "retrieval", training, surfaces)
            for raw in (src.png, answer["png"]):
                h = sha256(raw).hexdigest()
                if h not in added:
                    z.writestr(ZipInfo(h + ".png"), raw)
                    added.add(h)
            if case["source"] != sha256(src.png).hexdigest():
                raise ValueError("Changed enrolled source")
            arm = {
                k: answer[k]
                for k in ("training_id", "length", "stop", "verbatim_train")
            }
            arm.update(png=sha256(answer["png"]).hexdigest(), text=template.target_text)
            rows.append(
                dict(
                    id=src.id,
                    component=src.component,
                    source=case["source"],
                    arms=dict(nearest=arm),
                    seconds=elapsed,
                )
            )
    save(stage / (prefix + "emissions.json"), dict(cases=rows))


def verify(folder, pins):
    seal = read_json(folder / "freeze.json")
    if seal["bindings"] != pins:
        raise ValueError("Different release inputs")
    for name, h in seal["files"].items():
        if original.file_hash(folder / name) != h:
            raise ValueError(f"Changed frozen member {name}")
    return original.file_hash(folder / "freeze.json")


def freeze(preparation):
    from scripts.etym import tla_glossary_translation_data as data

    pins = {}
    bind(pins, data.RECEIPT, preparation)
    for split in SPLITS:
        for suffix in (".sources.jsonl.gz", ".sources.zip"):
            name = split + suffix
            bind(pins, data.PUBLIC / name, read_json(data.RECEIPT)["files"][name])
    bind_model(pins, READER, READER_SHA, "bindings")
    bind_model(pins, RETRIEVER, RETRIEVER_SHA, "pins")
    for path in (
        Path(__file__),
        Path(cues.__file__),
        Path(data.__file__),
        ROOT / "scripts/freeze_tla_translation.py",
        PROTOCOL,
    ):
        bind(pins, path)
    if OUT.exists():
        return verify(OUT, pins)
    reader = Reader.load(READER)
    all_sources = {}
    plans = {}
    summary = {}
    files = {}
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        for split in SPLITS:
            start = perf_counter()
            rows = []
            for src in data.inputs(split):
                if src.id in all_sources:
                    raise ValueError("Duplicate source ID")
                all_sources[src.id] = src
                rows.append(measure(reader, src))
            seconds = perf_counter() - start
            name = split + ".cues.jsonl.gz"
            ledger = b"".join(original.dump(r) + b"\n" for r in rows)
            (stage / name).write_bytes(gzip.compress(ledger, mtime=0))
            files[name] = original.file_hash(stage / name)
            summary[split] = dict(**counts(rows), seconds=seconds)
            plans[split] = panel(split, rows)
        passed = all(len(rows) == SIZE for rows in plans.values())
        if not passed:
            plans = {split: [] for split in SPLITS}
        save(
            stage / "census.json",
            dict(files=files, bindings=pins, splits=summary, passed=passed),
        )
        save(stage / "plan.json", dict(cases=plans, passed=passed))
        if passed:
            from ilm.visual_lm.tla_analogical_writer import EgyptianWriter

            writer = EgyptianWriter.load(RETRIEVER)
            training = {r.id: r for r in original.train()}
            surfaces = {r.target for r in training.values()}
            for split in SPLITS:
                nearest(
                    stage, plans[split], all_sources, writer, training, surfaces, split
                )
        seal = dict(
            bindings=pins,
            files={p.name: original.file_hash(p) for p in stage.iterdir()},
            passed=passed,
        )
        save(stage / "freeze.json", seal)
        stage.rename(OUT)
    return verify(OUT, pins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation-sha256", required=True)
    print(freeze(parser.parse_args().preparation_sha256))
