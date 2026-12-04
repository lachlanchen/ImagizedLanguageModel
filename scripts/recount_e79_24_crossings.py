"""Recount the early-grid network crossing for the completed 2^24 E79 run."""

import json
import os
from pathlib import Path

import numpy as np

from scripts.recount_e79_24_mixture import (
    DATA,
    DEST,
    EVIDENCE,
    ROOT,
    RUN,
    check,
    read,
    sha,
)


def test_bpc(path, pin, scale):
    check(sha(path) == pin, "Changed network probability archive")
    with np.load(path, allow_pickle=False) as f:
        p = f["test"].astype("float64")
    check(
        p.shape == (65535,) and np.all(np.isfinite(p) & (p > 0) & (p <= 1)),
        "Invalid test probabilities",
    )
    return float(-np.log2(np.maximum(p, 1e-12)).mean() * scale)


def run():
    check(len(os.sched_getaffinity(0)) == 1, "Use one CPU")
    mixture = read(DEST)
    provenance = {}

    def bind(p):
        h = sha(p)
        provenance[str(p.relative_to(ROOT))] = h
        return h

    bind(Path(__file__).resolve())
    bind(DEST)
    c = RUN / "run.json"
    check(bind(c) == mixture["bindings"][str(c.relative_to(ROOT))], "Changed E79 run")
    lopt = read(c)["operations"]["operations_per_token"]
    c = EVIDENCE / "minimind_baseline/operations_per_token.json"
    bind(c)
    nopt = read(c)["network"]["operations_per_token_to_train"]
    result = {}
    for s in ("A", "B"):
        base = DATA / ("setting_" + s)
        folder = base / "plain_early"
        cert = folder / "qualification.json"
        bind(cert)
        qual = read(cert)
        check(
            bind(folder / "log.jsonl") == qual["log_sha256"]
            and bind(folder / "activation.json") == qual["activation_sha256"],
            "Early curve metadata changed",
        )
        evs = [json.loads(x) for x in (folder / "log.jsonl").read_bytes().splitlines()]
        check(
            len(evs) == len(qual["evals_sha256"]) == 21
            and sum(r["step"] == 0 for r in evs) == 1,
            "Unexpected early grid",
        )
        manifest = read(DATA / s / "manifest.json")
        scale = manifest["test_tokens"] / manifest["test_characters"]
        total_cost = manifest["train_tokens"] * lopt
        # Recount the terminal learner's frozen test losses directly, leaving token zero out.
        f = RUN / "evals" / f"at_{manifest['train_tokens']}.npz"
        check(
            bind(f) == mixture["bindings"][str(f.relative_to(ROOT))],
            "Changed learner evaluation",
        )
        with np.load(f, allow_pickle=False) as a:
            target = float(
                a["also_test_frozen" if s == "A" else "test_frozen"][1:].mean(
                    dtype="float64"
                )
                * scale
            )
        check(
            abs(target - mixture["settings"][s]["all"]["learner_bpc"]) < 1e-12,
            "Wrong learner endpoint",
        )
        curve = []
        for r in evs:
            p = folder / "evals" / f"step_{r['step']:08d}.npz"
            score = test_bpc(p, qual["evals_sha256"][p.name], scale)
            check(
                abs(score - r["bits_per_character"]["test"]["network"]) < 2e-4,
                "Log/array mismatch",
            )
            check(
                r["tokens_seen"] == r["step"] * 16384
                and (not curve or r["step"] > curve[-1]["step"]),
                "Invalid update count",
            )
            ops = r["tokens_seen"] * nopt
            curve.append(
                dict(
                    step=r["step"],
                    tokens=r["tokens_seen"],
                    seconds=r["trained_seconds"],
                    operations=ops,
                    ratio=ops / total_cost,
                    bpc=score,
                )
            )
        reg_log = base / "plain/log.jsonl"
        check(
            bind(reg_log) == mixture["bindings"][str(reg_log.relative_to(ROOT))],
            "Wrong primary log",
        )
        reg = min(
            map(json.loads, reg_log.read_bytes().splitlines()),
            key=lambda r: abs(r["trained_seconds"] - 300),
        )
        original = base / "plain/evals" / f"step_{reg['step']:08d}.npz"
        primary = test_bpc(
            original, mixture["bindings"][str(original.relative_to(ROOT))], scale
        )
        early = min(curve, key=lambda r: abs(r["seconds"] - 300))
        difference = abs(early["bpc"] - primary)
        check(
            difference <= 0.05
            and abs(difference - qual["qualification"]["absolute_difference_bpc"])
            < 1e-10,
            "Calibration mismatch",
        )
        i = next(i for i, r in enumerate(curve) if r["bpc"] <= target)
        check(i > 0 and primary <= target, "Expected first five-minute interval")
        lo, hi = curve[i - 1 : i + 1]
        result[s] = dict(
            learner_train_tokens=manifest["train_tokens"],
            learner_training_operations=total_cost,
            learner_test_bpc=target,
            calibration=dict(
                registered_step=reg["step"],
                registered_seconds=reg["trained_seconds"],
                registered_bpc=primary,
                early_step=early["step"],
                early_seconds=early["seconds"],
                early_bpc=early["bpc"],
                absolute_difference_bpc=difference,
                within_005=True,
            ),
            prior=lo,
            first_reaching=hi,
            at_least_factor_50=(
                True if lo["ratio"] >= 50 else False if hi["ratio"] < 50 else None
            ),
            early_grid=curve,
        )
    path = DEST.with_name("early_crossings.json")
    raw = (
        json.dumps(
            dict(
                settings=result,
                bindings=provenance,
                learner_operations_per_token=lopt,
                network_operations_per_token=nopt,
                scope="Separate qualified 15-second early network runs. Ratios count online training arithmetic at saved checkpoints. Initialization, code construction, time and energy are separate.",
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()
    if path.exists():
        check(path.read_bytes() == raw, "Different crossing receipt")
    else:
        path.write_bytes(raw)
    print(
        json.dumps(
            {
                s: {k: v for k, v in r.items() if k != "early_grid"}
                for s, r in result.items()
            }
        ),
        sha(path),
    )


if __name__ == "__main__":
    run()
