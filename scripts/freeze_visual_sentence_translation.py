"""Freeze source-only Chinese-to-English answers and optical student vectors before assessment."""

import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np
import torch

from ilm.visual_lm.translation_memory import TranslationMemory
from scripts.freeze_visual_usage import Archive, digest, save
from scripts import write_visual_translation as cli
from scripts.write_visual_usage import ROOT, open_png, native

EV = ROOT / "references/evidence"
DEST = EV / "visual_sentence_translation"
PART = EV / "visual_translation_partition"
RESERVATION = EV / "visual_sentence_translation_assessment/reservation.json"


def pin_files(comparison_sha, reservation_sha, index_sha):
    pins = {}

    def pin(path, expected):
        if digest(path) != expected:
            raise ValueError(f"Changed {path.name}")
        pins[str(path.relative_to(ROOT))] = expected

    def bind_dir(directory, filename, expected):
        path = directory / filename
        pin(path, expected)
        r = json.loads(path.read_bytes())
        for n, h in r["files"].items():
            if Path(n).name != n:
                raise ValueError("Invalid asset name")
            pin(directory / n, h)
        return r

    cp = cli.MODEL / "comparison.json"
    pin(cp, comparison_sha)
    cmp = json.loads(cp.read_bytes())
    for arm in ("genuine", "permuted"):
        fit = bind_dir(cli.MODEL / arm, "fit.json", cmp["fit_sha256"][arm])
        if set(fit["files"]) != {
            "writer.safetensors",
            "architecture.json",
            "output.json",
            "ink.bin.gz",
            "training.jsonl.gz",
        }:
            raise ValueError(f"Incomplete {arm} assets")
    idx = bind_dir(cli.BANK, "index.json", index_sha)
    for name, h in idx["bindings"].items():
        pin(ROOT / name, h)
    pin(RESERVATION, reservation_sha)
    for name in ("sources.zip", "sources.jsonl"):
        path = PART / name
        pin(path, digest(path))
    for name in (
        "references/visual_translation_writer_protocol.md",
        "references/visual_sentence_translation_assessment_protocol.md",
        "references/visual_translation_memory_protocol.md",
        "scripts/freeze_visual_sentence_translation.py",
        "scripts/write_visual_translation.py",
        "ilm/visual_lm/translation_memory.py",
        "ilm/visual_lm/translation_writer.py",
    ):
        path = ROOT / name
        pin(path, digest(path))
    return pins


def generate(sources, students, bank, archive):
    cases = []
    vectors = defaultdict(list)
    packed = Archive(archive)
    seen = set()
    for item in sources:
        if item.id in seen:
            raise ValueError("Duplicate source")
        seen.add(item.id)
        arms = {}
        conditions = {arm: rt.condition(item.png) for arm, rt in students.items()}
        for arm, state in conditions.items():
            v = np.asarray(state.vector)
            if (
                v.dtype != np.float32
                or v.shape != (1024,)
                or not np.isclose(np.linalg.norm(v), 1, atol=1e-4)
            ):
                raise ValueError("Invalid predicted sentence vector")
            vectors[arm].append(v.copy())
        for name, arm, mode in (
            ("genuine_free", "genuine", "free"),
            ("shuffled_free", "permuted", "free"),
            ("hybrid", "genuine", "hybrid"),
            ("nearest", "genuine", "nearest"),
            ("lexical", "genuine", "lexical"),
        ):
            rt = students[arm]
            if mode == "lexical":
                raw, stop, length, trace = cli.answer(rt, bank, item.png, mode)
            else:
                raw, stop, length, trace = cli.answer_conditioned(
                    rt, bank, conditions[arm], mode
                )
            if length:
                if len(native(raw)[0]) != length:
                    raise ValueError("Optical readback differs")
            else:
                im = open_png(raw)
                if (
                    im.size != (1, 32)
                    or im.mode != "L"
                    or im.getextrema() != (255, 255)
                ):
                    raise ValueError("Invalid empty strip")
            if (
                stop not in ("eos", "cap", "copied_end")
                or (stop == "cap" and length != 192)
                or (stop == "copied_end") != (mode in ("nearest", "lexical"))
            ):
                raise ValueError("Invalid stop")
            arms[name] = dict(png=packed.put(raw), length=length, stop=stop, **trace)
        cases.append(
            dict(
                id=item.id,
                domain=item.domain,
                component=item.component,
                source=packed.put(item.png),
                arms=arms,
            )
        )
        if len(cases) % 16 == 0:
            print("Released sources", len(cases), flush=True)
    domains = defaultdict(list)
    for row in cases:
        domains[row["domain"]].append(row)
    for members in domains.values():
        for i, row in enumerate(members):
            donor = members[(i + 1) % len(members)]
            row["arms"]["exchanged"] = dict(
                donor["arms"]["hybrid"], donor_id=donor["id"]
            )
    return cases, {a: np.stack(v) for a, v in vectors.items()}


@torch.inference_mode()
def freeze(comparison_sha, reservation_sha, index_sha):
    from scripts.etym import visual_translation_partition as corpus
    from ilm.visual_lm.translation_writer import Translator

    pins = pin_files(comparison_sha, reservation_sha, index_sha)
    if not DEST.exists():
        students = {a: Translator.load(cli.MODEL / a) for a in ("genuine", "permuted")}
        bank = TranslationMemory.load(cli.BANK)
        start = monotonic()
        with TemporaryDirectory(dir=DEST.parent) as tmp:
            stage = Path(tmp) / "release"
            stage.mkdir()
            with ZipFile(stage / "pixels.zip", "w") as z:
                cases, vectors = generate(corpus.inputs(), students, bank, z)
            if {
                d: sum(r["domain"] == d for r in cases) for d in ("tatoeba", "kaikki")
            } != {"tatoeba": 128, "kaikki": 128} or len(cases) != 256:
                raise ValueError("Incomplete reserved sources")
            np.savez(stage / "students.npz", **vectors)
            save(
                stage / "emissions.json",
                dict(
                    cases=cases,
                    seconds=monotonic() - start,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                ),
            )
            files = {
                n: digest(stage / n)
                for n in ("students.npz", "emissions.json", "pixels.zip")
            }
            save(
                stage / "freeze.json",
                dict(
                    files=files,
                    bindings=pins,
                    device="cpu",
                    threads=1,
                    sources=len(cases),
                ),
            )
            stage.rename(DEST)
    receipt = json.loads((DEST / "freeze.json").read_bytes())
    if (
        receipt["bindings"] != pins
        or set(receipt["files"]) != {"students.npz", "emissions.json", "pixels.zip"}
        or any(digest(DEST / n) != h for n, h in receipt["files"].items())
    ):
        raise ValueError("Changed release")
    print("Verified", digest(DEST / "freeze.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison", "reservation", "index"):
        parser.add_argument("--" + name + "-sha256", required=True)
    a = parser.parse_args()
    torch.set_num_threads(1)
    work = ROOT / "artifacts/visual_sentence_translation"
    work.mkdir(exist_ok=True, parents=True)
    with (work / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(a.comparison_sha256, a.reservation_sha256, a.index_sha256)
