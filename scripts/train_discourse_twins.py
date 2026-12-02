"""Train one registered source-conditioned visual writer. The GPU owner runs both serially."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import time

import torch
from safetensors.torch import save_file

from ilm.visual_lm.discourse_actions import WordImages, batch_for

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/discofuse_paired_writer"
DATA = WORK / "data"
PROTOCOL = ROOT / "references/discofuse_paired_writer_protocol.md"
CODE = [
    PROTOCOL,
    Path(__file__),
    ROOT / "ilm/visual_lm/discourse_actions.py",
    ROOT / "ilm/visual_lm/discofuse_writer.py",
    ROOT / "ilm/visual_lm/natural_reason.py",
]
FAMILIES, BATCH, BUDGET, SEED = 1_000_000, 16, 86400, 261203


def digest(path):
    value = sha256()
    with open(path, "rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            value.update(block)
    return value.hexdigest()


def atomic(path, write):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        prefix="." + path.name, dir=path.parent, delete=False
    ) as tmp:
        name = Path(tmp.name)
    try:
        write(name)
        with name.open("rb") as stream:
            os.fsync(stream.fileno())
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def save_json(path, value):
    atomic(
        path,
        lambda file: file.write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        ),
    )


@contextmanager
def single_owner(path):
    with path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def examples(rows, arm):
    result = []
    for row in rows:
        original = (row["src"], row["groups"])
        second = (row["twin_src"], row["twin_groups"]) if arm == "paired" else original
        result.extend((original, second))
    return result


@torch.inference_mode()
def save_specimens(model, index, run, data, families):
    """Record free writing at fixed exposure on the same two training families."""
    from ilm.visual_lm.grounded_ink import render_answer
    from ilm.visual_lm.natural_reason import picture

    output = run / "training_samples" / f"{families:07d}"
    if output.exists():
        return
    cohort = {}
    with (data / "train.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            cohort.setdefault(row["kind"], row)
            if len(cohort) == 2:
                break
    if set(cohort) != {"hedge", "exchange"}:
        raise ValueError("Training examples for both registered edits are required")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "specimens"
        stage.mkdir()
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
            str(stage / "model.safetensors"),
        )
        records = []
        model.eval()
        for kind, row in cohort.items():
            for prefix in ("", "twin_"):
                words = row[prefix + "src"]
                stem = f"{kind}-{prefix or 'original'}".rstrip("_")
                groups, trace = model.generate(
                    words, index.features_for(words), index, max_steps=100
                )

                def render(groups):
                    return render_answer(
                        [[index.word_ink(w) for w in g] for g in groups]
                    )

                picture([index.word_ink(w) for w in words]).save(
                    stage / (stem + "-source.png")
                )
                render(row[prefix + "groups"]).save(stage / (stem + "-reference.png"))
                render(groups).save(stage / (stem + "-answer.png"))
                records.append(
                    dict(
                        id=row["id"],
                        stem=stem,
                        stopped=trace["stopped"],
                        steps=trace["steps"],
                        exact=trace["stopped"] and groups == row[prefix + "groups"],
                    )
                )
        model.train()
        save_json(
            stage / "receipt.json",
            dict(
                families=families,
                cases=records,
                selection="First training family of each edit type in release order",
                hashes={p.name: digest(p) for p in sorted(stage.iterdir())},
            ),
        )
        stage.replace(output)


def epoch(arm, data, run):
    from ilm.visual_lm.discofuse_writer import DiscourseWriter

    run.mkdir(parents=True, exist_ok=True)
    with single_owner(run / "owner.lock"):
        if (run / "complete.json").exists():
            return
        if not torch.cuda.is_available() or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("The registered fit requires an RTX 4090-class GPU")
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("high")
        torch.set_num_threads(2)
        bindings = {str(p.relative_to(ROOT)): digest(p) for p in CODE}
        bindings["data_manifest"] = digest(data / "manifest.json")
        index = WordImages(data)
        model = DiscourseWriter(bank_size=len(index.bank_ids)).cuda()
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        checkpoint = run / "checkpoint.pt"
        elapsed = families = offset = steps = positions = 0
        if checkpoint.is_file():
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if ck["bindings"] != bindings or ck["arm"] != arm:
                raise ValueError("Checkpoint belongs to another fit or code revision")
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            torch.random.set_rng_state(ck["cpu_rng"])
            torch.cuda.set_rng_state(ck["cuda_rng"])
            elapsed, families, offset, steps, positions = [
                ck[k]
                for k in ("elapsed_seconds", "families", "offset", "steps", "positions")
            ]
            del ck
        start = last = time.monotonic()
        interrupted = False

        def finish_step(signum, frame):
            nonlocal interrupted
            interrupted = True

        signal.signal(signal.SIGTERM, finish_step)
        signal.signal(signal.SIGINT, finish_step)

        def save(reason, loss):
            torch.cuda.synchronize()
            progress = dict(
                arm=arm,
                families=families,
                sequences=2 * families,
                steps=steps,
                offset=offset,
                positions=positions,
                elapsed_seconds=elapsed + time.monotonic() - start,
                reason=reason,
                loss_nats_per_sequence=loss,
                device=torch.cuda.get_device_name(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                seed=SEED,
                batch_families=BATCH,
            )
            ck = dict(
                **progress,
                bindings=bindings,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                cpu_rng=torch.random.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            )
            atomic(checkpoint, lambda p: torch.save(ck, p))
            with (run / "progress.jsonl").open("a") as stream:
                print(json.dumps(progress, allow_nan=False), file=stream, flush=True)
            print(json.dumps(progress, allow_nan=False), flush=True)
            return progress

        specimen_exposures = {0, 10_000, 100_000, 250_000, 500_000, FAMILIES}
        if not checkpoint.exists():
            save("initial", None)
        if families in specimen_exposures:
            save_specimens(model, index, run, data, families)
        with (data / "train.jsonl").open("rb") as stream:
            stream.seek(offset)
            loss_value = None
            while families < FAMILIES:
                seconds = elapsed + time.monotonic() - start
                if interrupted or seconds >= BUDGET:
                    rec = save("signal" if interrupted else "time_ceiling", loss_value)
                    if not interrupted:
                        save_json(run / "incomplete.json", rec)
                    raise SystemExit(75 if interrupted else 76)
                rows = []
                for _ in range(min(BATCH, FAMILIES - families)):
                    line = stream.readline()
                    if not line:
                        raise ValueError(
                            "Training roster ended before one million distinct families"
                        )
                    rows.append(json.loads(line))
                batch = batch_for(index, examples(rows, arm), device="cuda")
                lr = 0.0001 + 0.00045 * (1 + math.cos(math.pi * families / FAMILIES))
                for g in opt.param_groups:
                    g["lr"] = lr * min(1.0, (steps + 1) / 200)
                opt.zero_grad(set_to_none=True)
                loss = -model.sequence_logp(batch).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Nonfinite sequence loss at family {families}"
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                loss_value = loss.detach().item()
                steps += 1
                families += len(rows)
                positions += int(batch["targets"].ne(-3).sum())
                offset = stream.tell()
                if families in specimen_exposures:
                    save("training_sample", loss_value)
                    save_specimens(model, index, run, data, families)
                    last = time.monotonic()
                elif time.monotonic() - last >= 285:
                    save("progress", loss_value)
                    last = time.monotonic()
            if stream.readline():
                raise ValueError("Training roster exceeds registered family count")
        rec = save("final", loss_value)
        atomic(
            run / "model.safetensors",
            lambda p: save_file(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in model.state_dict().items()
                },
                str(p),
            ),
        )
        atomic(run / "motors.zip", index.export_motors)
        save_json(
            run / "complete.json",
            dict(
                **rec,
                bindings=bindings,
                weights_sha256=digest(run / "model.safetensors"),
                motors_sha256=digest(run / "motors.zip"),
                parameters=sum(p.numel() for p in model.parameters()),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["ordinary", "paired"], required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    epoch(args.arm, args.data.resolve(), args.work / args.arm)
