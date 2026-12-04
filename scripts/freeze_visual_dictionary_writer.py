"""Publish candidate-free PNG replies of the two trained dictionary writers."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic, process_time
from zipfile import ZipFile

import torch

from ilm.visual_lm.usage_writer import CAP, Writer
from scripts import write_visual_usage as cli
from scripts.etym import visual_usage_lexicon as lex
from scripts.freeze_visual_usage import Archive, digest, save

ROOT = cli.ROOT
EV = ROOT / "references/evidence"
MODEL = ROOT / "models/visual_dictionary_writer"
DEST = EV / "visual_dictionary_writer"
PRIOR = EV / "visual_usage_planner"
SOURCE = EV / "kaikki_word_plan_inputs/sources.json"
ROSTER = EV / "visual_dictionary_assessment/reservation.json"
ARMS = ("broad", "repeated")
ASSETS = {
    "architecture.json",
    "ink.bin.gz",
    "output.json",
    "writer.safetensors",
    "training.jsonl.gz",
}


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def bindings(comparison_sha):
    pins = {}

    def bind(path, expected):
        rel = str(path.resolve().relative_to(ROOT))
        if rel in pins and pins[rel] != expected:
            raise ValueError(f"Conflicting binding for {rel}")
        verified(path, expected)
        pins[rel] = expected

    bind(MODEL / "comparison.json", comparison_sha)
    cmp = json.loads((MODEL / "comparison.json").read_bytes())
    for arm in ARMS:
        directory = MODEL / arm
        path = directory / "fit.json"
        bind(path, cmp["fit_sha256"][arm])
        fit = json.loads(path.read_bytes())
        if fit["arm"] != arm or fit["steps"] != 4120 or set(fit["files"]) != ASSETS:
            raise ValueError(f"Incomplete {arm} fit")
        for name, key in fit["files"].items():
            bind(directory / name, key)
        for name, key in fit["pins"].items():
            bind(ROOT / name, key)
    bind(SOURCE, "406ac804a9e927656fbeb46ae249b10b60f1dfe153478f21617d00e34cda3c0a")
    bind(ROSTER, "c79c40baa9ab78bad4269e706efc5b7e8e9c00987d0eb63afced6e655a50100a")
    bind(
        PRIOR / "freeze.json",
        "9831e3e3d37320286a56f8df8fdb0ba70ab710c858f32029adee60683780defd",
    )
    for name, key in json.loads((PRIOR / "freeze.json").read_bytes())["files"].items():
        bind(PRIOR / name, key)
    bind(lex.PREP, "becc6375fcfcd72ca46a350fa9fc18ff1c9ec80e27db0db8f80e5b7f9be07609")
    prep = json.loads(lex.PREP.read_bytes())
    bind(lex.EXTRA, prep["extra_sha256"])
    for name, key in prep["original_files"].items():
        bind(lex.src.PUBLIC / name, key)
    for path in (
        Path(__file__),
        Path(cli.__file__),
        Path(lex.__file__),
        ROOT / "references/visual_dictionary_writer_assessment_protocol.md",
    ):
        bind(path, digest(path))
    return pins


def training_glosses():
    chars = json.loads(lex.CHARS.read_bytes())
    usage = {r["gloss"] for r in lex.src.train()}
    repeated = usage | {lex.src.encode(r["gloss"], chars) for r in lex.old_rows()}
    broad = repeated | {
        lex.src.encode(r["gloss"], chars) for r in lex.read_rows(lex.EXTRA)
    }
    return {"prior": usage, "retrieval": usage, "repeated": repeated, "broad": broad}


def generate(rows, old_rows, writers, banks, archive, packed):
    seen = set()
    cases = []

    def original(h):
        raw = archive.read(h + ".png")
        if sha256(raw).hexdigest() != h:
            raise ValueError("Original source or control image changed")
        packed.put(raw)
        return raw

    def record(raw, stop, length, bank):
        if length:
            seq = cli.native(raw)[0]
        else:
            image = cli.open_png(raw)
            if (
                image.mode != "L"
                or image.size != (1, 32)
                or image.getextrema() != (255, 255)
            ):
                raise ValueError("Invalid empty image")
            seq = ()
        if (
            length != len(seq)
            or length > CAP
            or stop not in ("cap", "eos")
            or (stop == "cap" and length != CAP)
        ):
            raise ValueError("Invalid emitted length or stop")
        return dict(
            png=packed.put(raw), length=length, stop=stop, verbatim_train=seq in bank
        )

    for row, old in zip(rows, old_rows, strict=True):
        if (row["id"], row["head"]) != (old["id"], old["head"]) or len(
            row["examples"]
        ) != 2:
            raise ValueError("Changed source head")
        head = original(row["head"])
        examples = []
        for item, prev in zip(row["examples"], old["examples"], strict=True):
            if (item["id"], item["png"]) != (prev["id"], prev["png"]) or item[
                "id"
            ] in seen:
                raise ValueError("Changed or repeated usage")
            seen.add(item["id"])
            usage = original(item["png"])
            arms = {
                a: record(*writers[a].generate(head, usage), banks[a]) for a in ARMS
            }
            for a in ("prior", "retrieval"):
                saved = prev["arms"][a]
                arms[a] = record(
                    original(saved["png"]), saved["stop"], saved["length"], banks[a]
                )
                if arms[a] != saved or (
                    a == "prior" and any(saved[k] != v for k, v in item[a].items())
                ):
                    raise ValueError(f"{a} original changed")
            examples.append(dict(id=item["id"], png=item["png"], arms=arms))
        for item, mate in zip(examples, reversed(examples), strict=True):
            item["arms"]["exchanged"] = dict(mate["arms"]["broad"], donor_id=mate["id"])
        cases.append(dict(id=row["id"], head=row["head"], examples=examples))
        if len(cases) % 24 == 0:
            print("Completed headwords", len(cases), flush=True)
    return cases


@torch.inference_mode()
def freeze(comparison_sha):
    pins = bindings(comparison_sha)
    if not DEST.exists():
        rows = json.loads(SOURCE.read_bytes())["cases"]
        if len(rows) != 204 or len({r["id"] for r in rows}) != 204:
            raise ValueError("Incomplete source roster")
        controls = json.loads((PRIOR / "emissions.json").read_bytes())["cases"]
        writers = {a: cli.PageWriter(*Writer.load(MODEL / a, "cpu")) for a in ARMS}
        banks = training_glosses()
        start, cpu = monotonic(), process_time()
        with TemporaryDirectory(dir=DEST.parent) as tmp:
            stage = Path(tmp) / "release"
            stage.mkdir()
            with ZipFile(PRIOR / "pixels.zip") as old, ZipFile(
                stage / "pixels.zip", "w"
            ) as new:
                packed = Archive(new)
                cases = generate(rows, controls, writers, banks, old, packed)
            save(
                stage / "emissions.json",
                dict(
                    cases=cases,
                    pngs=len(packed.seen),
                    elapsed_seconds=monotonic() - start,
                    cpu_seconds=process_time() - cpu,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                ),
            )
            files = {p: digest(stage / p) for p in ("emissions.json", "pixels.zip")}
            save(
                stage / "freeze.json",
                dict(
                    bindings=pins, files=files, heads=len(rows), device="cpu", threads=1
                ),
            )
            stage.rename(DEST)
    final = json.loads((DEST / "freeze.json").read_bytes())
    if (
        final["bindings"] != pins
        or final["heads"] != 204
        or set(final["files"]) != {"emissions.json", "pixels.zip"}
    ):
        raise ValueError("Existing release has different bindings")
    for p, h in final["files"].items():
        verified(DEST / p, h)
    print("Verified", digest(DEST / "freeze.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    work = ROOT / "artifacts/visual_dictionary_writer"
    work.mkdir(parents=True, exist_ok=True)
    with (work / "emission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(args.comparison_sha256)
