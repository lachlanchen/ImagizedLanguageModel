"""Freeze full planned definitions on the separately projected Chinese input PNGs."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic, process_time
from zipfile import ZipFile, ZipInfo

from ilm.visual_lm import usage_planner as core
from scripts import train_usage_planner as training, write_usage_planner as cli


ROOT = training.ROOT
PUBLIC = ROOT / "references/evidence/visual_usage_planner"


def release(writer, roster, original, out):
    emitted = []
    seen = set()
    with ZipFile(original) as previous, ZipFile(out / "pixels.zip", "w") as archive:

        def put(raw):
            h = sha256(raw).hexdigest()
            if h not in seen:
                archive.writestr(ZipInfo(h + ".png"), raw)
                seen.add(h)
            return h

        def get(h):
            raw = previous.read(h + ".png")
            if put(raw) != h:
                raise ValueError("Original PNG differs")
            return raw

        for c in roster:
            if set(c) != {"id", "head", "examples"} or len(c["examples"]) != 2:
                raise ValueError("Expected source-only paired roster")
            head = get(c["head"])
            examples = []
            for q in c["examples"]:
                if set(q) != {"id", "png", "prior"}:
                    raise ValueError("Unexpected query input")
                example = get(q["png"])
                plan, retrieval, trace = writer.native(head, example)
                arms = {}
                for arm, seq in (("planned", plan), ("retrieval", retrieval)):
                    raw = core.output_png(seq, writer.ink)
                    if core.read_png(raw) != seq:
                        raise ValueError("Changed emitted tiles")
                    arms[arm] = dict(
                        png=put(raw),
                        length=len(seq),
                        stop="eos",
                        verbatim_train=seq in writer.glosses,
                    )
                arms["planned"].update(trace)
                prior = q["prior"]
                old = core.read_png(get(prior["png"]))
                if len(old) != prior["length"] or prior["stop"] not in ("cap", "eos"):
                    raise ValueError("Invalid former free answer")
                arms["prior"] = dict(**prior, verbatim_train=old in writer.glosses)
                examples.append(dict(id=q["id"], png=q["png"], arms=arms))
            for i, q in enumerate(examples):
                mate = examples[1 - i]
                q["arms"]["exchanged"] = dict(
                    **mate["arms"]["planned"], donor_id=mate["id"]
                )
            emitted.append(dict(id=c["id"], head=c["head"], examples=examples))
    return dict(cases=emitted, pngs=len(seen))


def freeze(fit_sha):
    fit_path = training.MODEL / "fit.json"
    if training.digest(fit_path) != fit_sha:
        raise ValueError("Unauthenticated fit")
    fit = json.loads(fit_path.read_bytes())
    pins = training.bindings()
    if pins != fit["bindings"]:
        raise ValueError("Fit inputs differ")
    checkpoint = training.MODEL / "planner.joblib"
    direct = {fit_path: fit_sha, checkpoint: fit["checkpoint_sha256"]}
    source = json.loads(training.PROJECTION.read_bytes())
    old = training.ORIGINAL.parent / "pixels.zip"
    original_seal = json.loads(training.ORIGINAL.read_bytes())
    if (
        source["freeze_sha256"] != training.FREEZE_SHA
        or source["pixels_sha256"] != original_seal["files"]["pixels.zip"]
    ):
        raise ValueError("Projection/previous freeze mismatch")
    direct[old] = source["pixels_sha256"]
    for p in (Path(__file__), Path(cli.__file__)):
        direct[p] = training.digest(p)
    for p, h in direct.items():
        if training.digest(p) != h:
            raise ValueError(f"Changed emission input {p}")
        pins[str(p.relative_to(ROOT))] = h
    if len(source["cases"]) != 204 or len({r["id"] for r in source["cases"]}) != 204:
        raise ValueError("Expected all heads")
    if not PUBLIC.exists():
        start, cpu = monotonic(), process_time()
        with TemporaryDirectory(dir=PUBLIC.parent) as tmp:
            stage = Path(tmp) / "release"
            stage.mkdir()
            result = release(core.Planner.load(checkpoint), source["cases"], old, stage)
            result.update(
                elapsed_seconds=monotonic() - start,
                cpu_seconds=process_time() - cpu,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            (stage / "emissions.json").write_text(
                json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
            )
            seal = dict(
                files={
                    n: training.digest(stage / n)
                    for n in ("pixels.zip", "emissions.json")
                },
                bindings=pins,
                heads=204,
            )
            (stage / "freeze.json").write_text(json.dumps(seal, indent=2) + "\n")
            stage.rename(PUBLIC)
    seal = json.loads((PUBLIC / "freeze.json").read_bytes())
    expected = {
        n: training.digest(PUBLIC / n) for n in ("emissions.json", "pixels.zip")
    }
    if seal["files"] != expected or seal["bindings"] != pins or seal["heads"] != 204:
        raise ValueError("Existing release differs")
    print("Freeze verified", training.digest(PUBLIC / "freeze.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit-sha256", required=True)
    args = p.parse_args()
    training.limits()
    with (ROOT / "artifacts/visual_usage_planner/production.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(args.fit_sha256)
