"""Recount both ordered translation stages from the isolated FIT pack and terminal states."""

from collections import Counter
import gzip
from hashlib import sha256
from itertools import zip_longest
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.torch import load_file
import torch

from scripts.etym import visual_translation_partition as data

ROOT = data.corpus.ROOT
MODEL = ROOT / "models/visual_block_translation"
WORK = ROOT / "artifacts/visual_block_translation"
OUT = ROOT / "references/evidence/ordered_translation_training_audit/recount.json"
FIT_SHA = "9b9423b66f1365f753add90e38d1b3d1b4353227ff4853b8a88371d76484688e"
CODEC_SHA = "c62d9c2d7e49b7a75df31458f3256e1f6b9d64dad1875adbdb723e34bdb54c27"
H = data.H


def compact(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def bound(path, h):
    check(H(path) == h, f"Digest differs: {path}")


def json_rows(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


def read_bank():
    ids, lengths, weights = [], [], []
    domains, alphabet = Counter(), set()
    reference = data.PUBLIC / "fit.ids.jsonl.gz"
    for row, meta in zip_longest(data.train(), json_rows(reference)):
        check(
            row
            and meta
            and all(
                getattr(row, k) == meta[k]
                for k in ("id", "domain", "component", "weight", "teacher_index")
            ),
            "FIT admission differs",
        )
        if not ids:
            first_png = data.png(row.zh, data.palette())
        ids.append(row.id)
        lengths.append(len(row.en) + 1)
        weights.append(row.weight)
        domains[row.domain] += 1
        alphabet.update(row.en)
    check(len(ids) == len(set(ids)) == 59898, "Duplicate or missing FIT row")
    lengths = np.array(lengths)
    blocks = (lengths + 3) // 4
    info = dict(
        rows=len(ids),
        domains=dict(domains),
        events_per_epoch=int(lengths.sum()),
        blocks_per_epoch=int(blocks.sum()),
        fit_order_sha256=sha256(compact(ids)).hexdigest(),
        distinct_english_glyphs=len(alphabet),
        classes_including_eos=len(alphabet) + 1,
    )
    return (
        info,
        lengths,
        blocks,
        np.array(weights, np.float32).astype(np.float64),
        first_png,
    )


def check_stage(stage, report, lengths, blocks, weights):
    codec = stage == "codec"
    batch, seed, warm, peak = (
        (128, 20261217, 64, 0.001) if codec else (64, 20261219, 256, 0.0004)
    )
    n = len(lengths)
    steps = 8 * math.ceil(n / batch)
    fields = (
        "target_events",
        "blocks",
        "eligible_predecessors",
        "replaced_predecessors",
    )
    totals = Counter()
    actual_schedule = []
    objective_drift = 0.0
    ledger = list(json_rows(MODEL / (stage + "_training.jsonl.gz")))
    for e in range(8):
        order = list(range(n))
        random.Random(seed + e).shuffle(order)
        for start in range(0, n, batch):
            ids = order[start : start + batch]
            record = ledger[len(actual_schedule)]
            actual_schedule.append(ids)
            step = len(actual_schedule)
            check(
                (record["step"], record["epoch"], record["indices"])
                == (step, e + 1, ids),
                "Batch order differs",
            )
            count = blocks[ids]
            eligible, replaced = 0, 0
            if not codec and e > 0:
                eligible = int(count.sum() - len(ids))
                width = int(count.max() - 1)
                usable = np.arange(width) < count[:, None] - 1
                draws = np.random.Generator(np.random.PCG64(20261220 + step)).random(
                    (len(ids), width)
                )
                replaced = int(np.count_nonzero((draws < 0.25) & usable))
            expected = [int(lengths[ids].sum()), int(count.sum()), eligible, replaced]
            check(
                [record[k] for k in fields] == expected,
                "Events, block counts or replacements differ",
            )
            totals.update(dict(zip(fields, expected)))
            check(
                record["weight_sum"] == float(weights[ids].sum()),
                "FIT sample weights differ",
            )
            rate = peak * (
                step / warm
                if step <= warm
                else 0.1
                + 0.45 * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))
            )
            check(
                math.isclose(rate, record["lr"], rel_tol=1e-14), "Learning rate differs"
            )
            check(
                all(
                    math.isfinite(record[k])
                    for k in ("loss", "nll", "auxiliary", "grad_norm", "seconds")
                ),
                "Nonfinite recorded update",
            )
            objective_drift = max(
                objective_drift,
                abs(
                    record["loss"]
                    - record["nll"]
                    - (1 if codec else 2) * record["auxiliary"]
                ),
            )
    check(
        len(ledger) == len(actual_schedule) == report["steps"] == steps
        and report["presentations"] == 8 * n
        and report["epochs"] == 8,
        "Totals differ",
    )
    check(
        all(totals[k] == report[k] for k in fields)
        and sha256(compact(actual_schedule)).hexdigest() == report["schedule_sha256"],
        "Schedule/receipt mismatch",
    )
    check(objective_drift < 2e-6, "Objective decomposition differs")
    state = load_file(MODEL / (stage + ".safetensors"))
    digest = sha256()
    for name, t in sorted(state.items()):
        digest.update(compact([name, list(t.shape), str(t.dtype)]))
        digest.update(t.contiguous().numpy().tobytes())
    check(report["terminal_sha256"] == digest.hexdigest(), "Terminal tensor differs")
    ck = torch.load(WORK / (stage + ".pt"), map_location="cpu", weights_only=True)
    check(
        ck["step"] == steps
        and ck["records"] == ledger
        and all(report[k] == v for k, v in ck["binding"].items()),
        "Checkpoint differs from receipt/ledger",
    )
    check(
        set(state) == set(ck["model"])
        and all(torch.equal(t, ck["model"][k]) for k, t in state.items()),
        "Checkpoint weight differs",
    )
    opt = ck["optimizer"]["state"]
    check(
        len(opt) == len(state) and all(x["step"].item() == steps for x in opt.values()),
        "Incomplete optimizer state",
    )
    return dict(
        steps=steps,
        epochs=8,
        presentations=8 * n,
        **totals,
        weight_sum_per_pass=float(weights.sum()),
        max_objective_decomposition_drift=objective_drift,
        optimizer_parameter_states=len(opt),
        terminal_tensor_sha256=digest.hexdigest(),
        checkpoint_sha256=H(WORK / (stage + ".pt")),
        training_cgroup=report["cgroup"],
        training_gpu_bytes=report["peak_gpu_bytes"],
        training_seconds=report["seconds"],
    )


def replay(first_png, hashes):
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "source.png").write_bytes(first_png)
        args = [
            sys.executable,
            "-m",
            "scripts.write_visual_block_translation",
            "--source",
            str(d / "source.png"),
            "--output",
            str(d / "answer.png"),
            "--blocks",
            str(d / "blocks.npy"),
            "--trace",
            str(d / "trace.json"),
        ]
        subprocess.run(args, check=True, capture_output=True)
        for name, h in hashes.items():
            bound(d / name, h)
            bound(MODEL / "fit_replay" / name, h)
        trace = json.loads((d / "trace.json").read_bytes())
        return dict(
            files=hashes,
            stop=trace["stop"],
            length=trace["length"],
            blocks=trace["block_count"],
        )


def main():
    torch.set_num_threads(1)
    bound(MODEL / "fit.json", FIT_SHA)
    bound(MODEL / "codec_fit.json", CODEC_SHA)
    codec, fit = [
        json.loads((MODEL / name).read_bytes())
        for name in ("codec_fit.json", "fit.json")
    ]
    check(codec["pins"] == fit["pins"], "Stage bindings differ")
    for k, v in fit["pins"].items():
        bound(ROOT / k, v)
    for r in (codec, fit):
        for name, h in r["files"].items():
            bound(MODEL / name, h)
    cohort, lengths, blocks, weights, first = read_bank()
    check(
        cohort == codec["cohort"] == fit["cohort"]
        and fit["frozen_codec_sha256"] == codec["terminal_sha256"],
        "Different codec or cohort",
    )
    reports = {
        r["stage"]: check_stage(r["stage"], r, lengths, blocks, weights)
        for r in (codec, fit)
    }
    report = dict(
        fit_sha256=FIT_SHA,
        codec_fit_sha256=CODEC_SHA,
        implementation_sha256=H(Path(__file__)),
        cohort=cohort,
        pinned_files_checked=len(fit["pins"]),
        stages=reports,
        cpu_first_fit_replay=replay(first, fit["first_fit_replay"]),
    )
    raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        check(OUT.read_bytes() == raw, "Existing audit differs")
    else:
        OUT.write_bytes(raw)
    print(H(OUT), flush=True)


if __name__ == "__main__":
    main()
