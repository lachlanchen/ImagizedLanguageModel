"""Fit the preregistered image-to-image dictionary writer using only the training bank."""

from collections import defaultdict
from contextlib import contextmanager
import fcntl
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import signal
import subprocess
import time

import torch
from torch.nn import functional as F

from ilm.visual_lm.usage_writer import END, Inventory, Writer, pad, source

WORK = Path("artifacts/visual_usage_writer")
MODEL = Path("models/visual_usage_writer")
PROTOCOL = Path("references/visual_usage_writer_protocol.md")
STEPS, WARMUP, SEED = 2400, 120, 20261204


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def gpu_claim():
    """Cooperate with the text experiment's existing GPU0 checkpoint/yield protocol."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=0")
    marker = Path("artifacts/e66b_like_text/visual_priority.json")
    marker.parent.mkdir(exist_ok=True, parents=True)
    temporary = marker.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(dict(pid=os.getpid(), reason="Visual usage definition writer"))
    )
    try:
        os.link(temporary, marker)
        try:
            with Path("artifacts/ilm_gpu0.lock").open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                free_host = (
                    int(
                        Path("/proc/meminfo")
                        .read_text()
                        .split("MemAvailable:")[1]
                        .split()[0]
                    )
                    * 1024
                )
                if min(free_host, shutil.disk_usage(".").free) < 48 * 2**30:
                    raise RuntimeError("Insufficient shared host or disk reserve")
                for _ in range(15):
                    available = int(
                        subprocess.check_output(
                            [
                                "nvidia-smi",
                                "-i",
                                "0",
                                "--query-gpu=memory.free",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                        ).strip()
                    )
                    if available >= 20480:
                        break
                    time.sleep(2)
                else:
                    raise RuntimeError("GPU0 free memory below 20 GiB")
                properties = torch.cuda.get_device_properties(0)
                torch.cuda.set_per_process_memory_fraction(
                    min(1, 22 * 2**30 / properties.total_memory), 0
                )
                yield
        finally:
            if marker.exists() and marker.samefile(temporary):
                marker.unlink()
    finally:
        temporary.unlink(missing_ok=True)


class Cycle:
    """Use each eligible record once per shuffle, including batches crossing epochs."""

    def __init__(self, items):
        self.items = list(items)
        self.cursor = len(self.items)

    def take(self, size, rng):
        if not self.items:
            raise ValueError("Empty sampling pool")
        picked = []
        while len(picked) < size:
            if self.cursor == len(self.items):
                rng.shuffle(self.items)
                self.cursor = 0
            end = min(len(self.items), self.cursor + size - len(picked))
            picked.extend(self.items[self.cursor : end])
            self.cursor = end
        return picked


class Bank:
    def __init__(self, rows, inv):
        self.rows = []
        groups = defaultdict(lambda: defaultdict(list))
        translations = []
        for i, row in enumerate(rows):
            h, x, g, t = [
                inv.ids_of(row[k] or ())
                for k in ("head", "example", "gloss", "translation")
            ]
            self.rows.append((h, x, g, t))
            groups[h][g].append(i)
            if t:
                translations.append(i)
        self.groups = [
            list(senses.values()) for senses in groups.values() if len(senses) >= 2
        ]
        self.pools = [
            Cycle(range(len(rows))),
            Cycle(translations),
            Cycle(range(len(self.groups))),
        ]
        self.rng = random.Random(SEED)

    def task(self, step):
        if step % 4 == 0 and self.groups:
            pairs = []
            for idx in self.pools[2].take(12, self.rng):
                a, b = self.rng.sample(self.groups[idx], 2)
                pairs.extend(
                    (self.rows[self.rng.choice(a)], self.rows[self.rng.choice(b)])
                )
            return "pair", pairs
        translation = step % 4 == 3 and bool(self.pools[1].items)
        rows = [self.rows[i] for i in self.pools[int(translation)].take(48, self.rng)]
        suppressed = set(self.rng.sample(range(48), 6))
        return ("translation" if translation else "definition"), [
            (h, () if i in suppressed else x, t if translation else g)
            for i, (h, x, g, t) in enumerate(rows)
        ]

    def snapshot(self):
        return self.rng.getstate(), [(p.items, p.cursor) for p in self.pools]

    def restore(self, state):
        rng, pools = state
        self.rng.setstate(rng)
        for p, (items, cursor) in zip(self.pools, pools, strict=True):
            p.items, p.cursor = items, cursor


def loss(net, kind, rows):
    dev = net.emb.weight.device
    if kind != "pair":
        src = pad([source(h, x, kind == "translation") for h, x, _ in rows], dev)
        sums, counts = net.costs(src, pad([(*y, END) for _, _, y in rows], dev))
        return (sums / counts).mean(), counts.sum()
    queries = pad([source(h, x) for h, x, _, _ in rows], dev)
    targets = pad([(*y, END) for _, _, y, _ in rows], dev)
    mem, mask = net.encode(queries)
    # For each head, rows are [usage A, usage B], crossed with [gloss A, gloss B].
    cross = (
        targets.reshape(-1, 2, targets.size(1))
        .repeat(1, 2, 1)
        .reshape(-1, targets.size(1))
    )
    sums, counts = net.costs_with_memory(
        mem.repeat_interleave(2, 0), mask.repeat_interleave(2, 0), cross
    )
    cost = (sums / counts).reshape(-1, 2, 2)
    was_training = net.training
    with torch.no_grad():
        net.eval()
        neutral, length = net.costs(
            pad([source(h, ()) for h, _, _, _ in rows], dev), targets
        )
        net.train(was_training)
    logits = 8 * ((neutral / length).view(-1, 1, 2) - cost)
    matching = torch.arange(2, device=dev).repeat(len(rows) // 2)
    return cost.diagonal(dim1=1, dim2=2).mean() + F.cross_entropy(
        logits.reshape(-1, 2), matching
    ), length.sum()


def rate(step):
    if step <= WARMUP:
        return 0.0006 * step / WARMUP
    return (
        0.00006
        + 0.00054 * (1 + math.cos(math.pi * (step - WARMUP) / (STEPS - WARMUP))) / 2
    )


@torch.no_grad()
def probe(net, bank):
    net.eval()
    vals = []
    # Evenly spaced training records, frozen solely by release order.
    samples = bank.rows[:: max(1, len(bank.rows) // 128)][:128]
    for b in range(0, len(samples), 16):
        batch = [(h, x, y) for h, x, y, _ in samples[b : b + 16]]
        vals.append(float(loss(net, "definition", batch)[0]) * len(batch))
    net.train()
    return sum(vals) / len(samples)


def fit(bank, inv, pins):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    net = Writer(inv).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=rate(1), weight_decay=0.01)
    checkpoint = WORK / "checkpoint.pt"
    step, previous, records = 0, 0.0, []
    initial = None
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=False, map_location="cpu")
        if pins != state["pins"]:
            raise RuntimeError("Checkpoint inputs differ")
        net.load_state_dict(state["writer"])
        opt.load_state_dict(state["optimizer"])
        bank.restore(state["sampling"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        step, previous, records, initial = (
            state["step"],
            state["elapsed"],
            state["records"],
            state["initial"],
        )
        del state
    started = time.monotonic()
    interrupt = []

    def stop(sig, frame):
        interrupt.append(sig)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    if initial is None:
        initial = probe(net, bank)
    while step < STEPS:
        step += 1
        kind, rows = bank.task(step)
        opt.param_groups[0]["lr"] = rate(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            objective, events = loss(net, kind, rows)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        elapsed = previous + time.monotonic() - started
        records.append(
            dict(
                step=step,
                task=kind,
                loss=float(objective.detach()),
                matched_events=int(events),
                gradient_norm=float(norm),
                lr=rate(step),
                elapsed=elapsed,
            )
        )
        if step % 100 == 0 or interrupt or elapsed >= 3600:
            temp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    pins=pins,
                    step=step,
                    elapsed=elapsed,
                    records=records,
                    initial=initial,
                    writer=net.state_dict(),
                    optimizer=opt.state_dict(),
                    sampling=bank.snapshot(),
                    rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                ),
                temp,
            )
            temp.replace(checkpoint)
            print(json.dumps(records[-1]), flush=True)
        if interrupt or (elapsed >= 3600 and step < STEPS):
            raise SystemExit("Checkpoint saved at interruption or 60-minute budget")
    final = probe(net, bank)
    stage = WORK / "terminal"
    stage.mkdir(exist_ok=True)
    net.save(stage, inv)
    with gzip.GzipFile(str(stage / "training.jsonl.gz"), "wb", mtime=0) as stream:
        for row in records:
            stream.write((json.dumps(row) + "\n").encode())
    result = dict(
        pins=pins,
        steps=step,
        seed=SEED,
        rows=len(bank.rows),
        translations=len(bank.pools[1].items),
        pairable_heads=len(bank.groups),
        parameters=sum(x.numel() for x in net.parameters()),
        train_shapes=inv.num_train - 7,
        output_shapes=len(inv.output),
        train_probe_before=initial,
        train_probe_after=final,
        probe="First 128 evenly spaced TRAIN rows; mean of per-definition nats/event incl EOS",
        gpu=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,
        precision="bfloat16 autocast, fp32 optimizer",
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        seconds=previous + time.monotonic() - started,
        matched_events=sum(r["matched_events"] for r in records),
        files={p.name: digest(p) for p in stage.iterdir() if p.name != "fit.json"},
    )
    (stage / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
    MODEL.parent.mkdir(exist_ok=True)
    stage.rename(MODEL)
    print(json.dumps(result), flush=True)


def main():
    from scripts.etym import prepare_kaikki_chinese_senses as data

    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK / "owner.lock").open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if MODEL.exists():
            raise SystemExit("Terminal model directory already exists")
        receipt = json.loads(data.RECEIPT.read_bytes())
        if not receipt["enough_dev"]:
            raise SystemExit("Preparation failed registered source requirement")
        torch.set_num_threads(2)
        rows = list(data.train())
        inv = Inventory.from_training(rows, data.palette())
        bank = Bank(rows, inv)
        del rows
        pins = {
            str(p): digest(p)
            for p in (
                PROTOCOL,
                data.RECEIPT,
                Path("scripts/train_visual_usage.py"),
                Path("ilm/visual_lm/usage_writer.py"),
            )
        }
        with gpu_claim():
            fit(bank, inv, pins)


if __name__ == "__main__":
    main()
