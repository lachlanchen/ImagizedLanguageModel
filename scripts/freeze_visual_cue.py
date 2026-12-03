"""Freeze the native, candidate-free development replies of both matched cue writers."""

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

from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts import write_visual_usage as cli
from scripts.write_visual_cue import generate
from scripts.etym import prepare_kaikki_chinese_senses as corpus
from scripts.freeze_visual_usage import Archive, digest, save


ROOT = cli.ROOT
EVIDENCE = ROOT / "references/evidence"
BASE = EVIDENCE / "visual_usage_planner"
DEST = EVIDENCE / "visual_cue_writer"
MODELS = ROOT / "models/visual_cue_writer"
PROJECTION = EVIDENCE / "kaikki_word_plan_inputs/sources.json"
ROSTER = EVIDENCE / "visual_cue_assessment/reservation.json"
ARM_DIRS = {"true_cue": "genuine", "swapped_cue": "exchanged"}
ASSETS = (
    "writer.safetensors",
    "architecture.json",
    "ink.bin.gz",
    "output.json",
    "cue_words.json",
    "training.jsonl.gz",
)
OLD_FREEZE = "9831e3e3d37320286a56f8df8fdb0ba70ab710c858f32029adee60683780defd"
SOURCE_SHA = "406ac804a9e927656fbeb46ae249b10b60f1dfe153478f21617d00e34cda3c0a"
ROSTER_SHA = "6a2ed7ae4a31e67fa4c8d1dddc5e4950e475e78913b04d72028628e8f0437857"


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def validate_inputs(fit_hashes):
    pins = {
        PROJECTION: SOURCE_SHA,
        ROSTER: ROSTER_SHA,
        BASE / "freeze.json": OLD_FREEZE,
    }
    check(BASE / "freeze.json", OLD_FREEZE)
    old = json.loads((BASE / "freeze.json").read_bytes())
    pins.update({BASE / name: value for name, value in old["files"].items()})
    for name in ("train.jsonl.gz", "characters.json"):
        path = EVIDENCE / "kaikki_chinese_senses" / name
        pins[path] = old["bindings"][str(path.relative_to(ROOT))]
    for path in (
        Path(__file__),
        Path(cli.__file__),
        Path(corpus.__file__),
        ROOT / "ilm/visual_lm/usage_writer.py",
        ROOT / "ilm/visual_lm/visual_cue_writer.py",
        ROOT / "scripts/write_visual_cue.py",
        ROOT / "references/visual_cue_writer_protocol.md",
        ROOT / "references/visual_cue_writer_assessment_protocol.md",
    ):
        pins[path] = digest(path)
    comparison_path = MODELS / "comparison.json"
    comparison = json.loads(comparison_path.read_bytes())
    pins[comparison_path] = digest(comparison_path)
    if (
        comparison["fit_sha256"]
        != {sub: fit_hashes[arm] for arm, sub in ARM_DIRS.items()}
        or comparison["matched"]["steps"] != 2048
    ):
        raise ValueError("Fit hashes or total matched updates differ")
    for arm, subdir in ARM_DIRS.items():
        home = MODELS / subdir
        path = home / "fit.json"
        pins[path] = fit_hashes[arm]
        check(path, pins[path])
        manifest = json.loads(path.read_bytes())
        if (
            manifest["arm"] != subdir
            or manifest["steps"] != 2048
            or set(manifest["files"]) != set(ASSETS)
            or manifest["initial_sha256"] != comparison["initial_sha256"]
            or manifest["schedule_sha256"] != comparison["schedule_sha256"]
        ):
            raise ValueError(f"Incomplete or unmatched fit {subdir}")
        for name in ASSETS:
            pins[home / name] = manifest["files"][name]
    for path, value in pins.items():
        check(path, value)
    return {str(p.relative_to(ROOT)): v for p, v in pins.items()}


def release(rows, controls, old_pixels, output_zip, writers, train_words):
    """Write all five replies. Only the two Chinese PNGs cross the inference API."""
    packed = Archive(output_zip)
    cases = []
    seen_ids = set()

    def original(key):
        raw = old_pixels.read(key + ".png")
        if sha256(raw).hexdigest() != key:
            raise ValueError("Original PNG digest mismatch")
        packed.put(raw)
        return raw

    def arm_record(raw, stop, length):
        if length == 0:
            im = cli.open_png(raw)
            if im.mode != "L" or im.size != (1, 32) or im.getextrema() != (255, 255):
                raise ValueError("Unexpected empty emission")
            sequence = ()
        else:
            sequence, _ = cli.native(raw)
        if (
            length != len(sequence)
            or stop not in ("eos", "cap")
            or (stop == "cap" and length != 192)
        ):
            raise ValueError("Invalid frozen stop or length")
        return dict(
            png=packed.put(raw),
            length=length,
            stop=stop,
            verbatim_train=sequence in train_words,
        )

    for row, old in zip(rows, controls, strict=True):
        if (row["id"], row["head"]) != (old["id"], old["head"]) or len(
            row["examples"]
        ) != 2:
            raise ValueError("Mismatched head binding")
        head = original(row["head"])
        examples = []
        for item, prev in zip(row["examples"], old["examples"], strict=True):
            if (item["id"], item["png"]) != (prev["id"], prev["png"]) or item[
                "id"
            ] in seen_ids:
                raise ValueError("Usage order or unique identity changed")
            seen_ids.add(item["id"])
            usage = original(item["png"])
            arms, cue_traces = {}, {}
            for arm, (net, inv) in writers.items():
                raw, trace = generate(net, inv, head, usage)
                arms[arm] = arm_record(raw, trace["stop"], trace["length"])
                cue_traces[arm] = {
                    k: v
                    for k, v in trace.items()
                    if k.startswith("cue_") or k == "slot_weight"
                }
            for arm in ("prior", "retrieval"):
                previous = prev["arms"][arm]
                kept = arm_record(
                    original(previous["png"]), previous["stop"], previous["length"]
                )
                if kept != previous or (
                    arm == "prior"
                    and any(kept[k] != v for k, v in item["prior"].items())
                ):
                    raise ValueError(f"Archived {arm} differs")
                arms[arm] = kept
            examples.append(
                dict(id=item["id"], png=item["png"], arms=arms, cue_traces=cue_traces)
            )
        for item, mate in zip(examples, reversed(examples), strict=True):
            item["arms"]["exchanged"] = dict(
                mate["arms"]["true_cue"], donor_id=mate["id"]
            )
        cases.append(dict(id=row["id"], head=row["head"], examples=examples))
        if len(cases) % 24 == 0:
            print(f"Complete headwords {len(cases)}/{len(rows)}", flush=True)
    return dict(cases=cases, pngs=len(packed.seen))


def freeze(fit_hashes):
    pins = validate_inputs(fit_hashes)
    if not DEST.exists():
        rows = json.loads(PROJECTION.read_bytes())["cases"]
        if len(rows) != 204 or len({r["id"] for r in rows}) != 204:
            raise ValueError("Incomplete development roster")
        controls = json.loads((BASE / "emissions.json").read_bytes())["cases"]
        writers = {
            arm: CueWriter.load(MODELS / subdir, "cpu")
            for arm, subdir in ARM_DIRS.items()
        }
        train_words = {row["gloss"] for row in corpus.train()}
        start, cpu = monotonic(), process_time()
        with TemporaryDirectory(dir=DEST.parent) as tmp:
            stage = Path(tmp) / "release"
            stage.mkdir()
            with ZipFile(BASE / "pixels.zip") as z, ZipFile(
                stage / "pixels.zip", "w"
            ) as out, torch.inference_mode():
                data = release(rows, controls, z, out, writers, train_words)
            data.update(
                elapsed_seconds=monotonic() - start,
                cpu_seconds=process_time() - cpu,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            save(stage / "emissions.json", data)
            files = {
                name: digest(stage / name) for name in ("emissions.json", "pixels.zip")
            }
            save(
                stage / "freeze.json",
                dict(files=files, bindings=pins, heads=204, device="cpu", threads=1),
            )
            stage.rename(DEST)
    final = json.loads((DEST / "freeze.json").read_bytes())
    if (
        final["bindings"] != pins
        or final["heads"] != 204
        or set(final["files"]) != {"emissions.json", "pixels.zip"}
    ):
        raise ValueError("Existing freeze differs")
    for name, value in final["files"].items():
        check(DEST / name, value)
    print("Verified", digest(DEST / "freeze.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genuine-fit-sha256", required=True)
    p.add_argument("--exchanged-fit-sha256", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    work = ROOT / "artifacts/visual_cue_writer"
    work.mkdir(exist_ok=True, parents=True)
    with (work / "emission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(
            {"true_cue": a.genuine_fit_sha256, "swapped_cue": a.exchanged_fit_sha256}
        )
