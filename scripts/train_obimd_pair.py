"""Train the registered OBIMD pair writer on the isolated TRAIN API."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
from safetensors.torch import save_file
import torch

from ilm.visual_lm import obimd_pair_writer as gap
from scripts.train_visual_block_translation import checkpoint, write_json
from scripts.train_visual_cue_writer import (
    encode,
    resource_group,
    signal_flag,
    state_hash,
)
from scripts.train_visual_translation_writer import gpu_claim
from scripts.write_visual_usage import ROOT

MODEL = ROOT / "models/obimd_pair_writer"
WORK = ROOT / "artifacts/obimd_pair_writer"
PROTOCOL = ROOT / "references/obimd_pair_writer_protocol.md"
SEED, EPOCHS, BATCH = 20261205, 8, 32


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bind(source, args):
    pins = {}

    def pin(path, expected=None):
        resolved = path.resolve()
        h = digest(resolved)
        if expected is not None and h != expected:
            raise ValueError(f"Binding differs for {path}")
        pins[str(resolved.relative_to(ROOT))] = h

    pin(PROTOCOL, "c3e6345be7c5bebea98a2b074ce4aca2cd59c4d0e88cd860f37eba500047d4d2")
    pin(source.RECEIPT, args.source_sha256)
    info = source.receipt()
    pin(Path(source.__file__), info["api_sha256"])
    pin(source.PROTOCOL, info["protocol_sha256"])
    for path, sha in (args.dev_seal, args.test_seal):
        pin(ROOT / path, sha)
        # Authenticate registration hashes without reading reserved case records.
    for path in (
        Path(__file__),
        Path(gap.__file__),
        ROOT / "scripts/write_obimd_pair.py",
        ROOT / "scripts/train_visual_block_translation.py",
        ROOT / "scripts/train_visual_cue_writer.py",
        ROOT / "scripts/train_visual_translation_writer.py",
    ):
        pin(path)
    return pins


class Bank:
    def __init__(self, groups, exemplars, device):
        self.labels = sorted(exemplars, key=lambda s: s.encode("utf-8"))
        keys = {k: i for i, k in enumerate(self.labels)}
        self.exemplars = exemplars
        self.counts = gap.Counts(len(keys))
        self.rows = []
        self.ids = []
        first_images = {}
        table = {}
        self.n_positions = 0
        for group in groups:
            bits = group.bits
            if len(bits) != len(group.labels):
                raise ValueError("Unaligned training group")
            im = []
            sign = []
            for tile, label in zip(bits, group.labels):
                if tile is not None:
                    if len(tile) != 512 or not any(tile):
                        raise ValueError("Bad training crop")
                    im.append(table.setdefault(tile, len(table)))
                    if label is not None:
                        first_images.setdefault(label, tile)
                else:
                    im.append(gap.MISSING)
                sign.append(keys.get(label, -1) if tile is not None else -1)
            legal = [
                k
                for k in range(1, len(im) - 2)
                if min(im[k - 1 : k + 3]) >= 0 and min(sign[k : k + 2]) >= 0
            ]
            m = legal.index(group.mask_start)
            starts = legal[m:] + legal[:m]
            if not self.ids:
                self.first_bits = bits
            self.n_positions += len(bits)
            self.ids.append(group.id)
            self.rows.append((im, sign, starts))
            self.counts.observe(sign)
        if (
            not self.ids
            or len(set(self.ids)) != len(self.ids)
            or first_images != exemplars
        ):
            raise ValueError(
                "Empty or duplicate group, or exemplar provenance mismatch"
            )
        src = np.frombuffer(b"".join(table), dtype=np.uint8).reshape(-1, 512).copy()
        self.tiles = torch.as_tensor(src, device=device)
        self.device = device

    def example(self, indices, epoch):
        texts = []
        labels = []
        bins = []
        targets = []
        starts = []
        for i in indices:
            im, sign, legal = self.rows[i]
            start = legal[epoch % len(legal)]
            starts.append(start)
            texts.append(gap.window(im, start))
            labels.append(gap.window(sign, start))
            targets.append(sign[start : start + 2])
            bins.append(gap.position_bin(start, len(im)))
        return [
            torch.tensor(x, device=self.device) for x in (texts, bins, targets, labels)
        ], starts


def schedule(n):
    for e in range(EPOCHS):
        order = np.random.default_rng(SEED + e).permutation(n).tolist()
        for start in range(0, n, BATCH):
            yield e, order[start : start + BATCH]


def train(bank, pins, stop, start):
    torch.manual_seed(SEED)
    net = gap.SignModel(len(bank.labels)).to(bank.device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0005, weight_decay=0.01, fused=(bank.device == "cuda")
    )
    schedule_rows = list(schedule(len(bank.rows)))
    binding = dict(
        pins=pins,
        schedule_sha256=hashlib.sha256(encode(schedule_rows)).hexdigest(),
        group_ids_sha256=hashlib.sha256(encode(bank.ids)).hexdigest(),
        initial_sha256=state_hash(net),
    )
    ledger = []
    used = 0.0
    checkfile = WORK / "checkpoint.pt"
    if checkfile.exists():
        ck = torch.load(checkfile, map_location="cpu", weights_only=False)
        ledger, used = ck["ledger"], ck["elapsed"]
        if (
            binding != ck["binding"]
            or len(ledger) != ck["step"]
            or len(ledger) > len(schedule_rows)
        ):
            raise ValueError("Incompatible checkpoint")
        for r, (e, inds) in zip(ledger, schedule_rows):
            expected = [bank.rows[i][2][e % len(bank.rows[i][2])] for i in inds]
            if r["epoch"] != e or r["indices"] != inds or r["starts"] != expected:
                raise ValueError("Invalid checkpoint exposures")
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        del ck
    resumed = len(ledger)
    per_epoch = math.ceil(len(bank.rows) / BATCH)
    for i in range(resumed, len(schedule_rows)):
        epoch, indices = schedule_rows[i]
        batch, starts = bank.example(indices, epoch)
        optimizer.zero_grad(set_to_none=True)
        pair, optical = net.losses(bank.tiles, *batch)
        loss = pair + 0.5 * optical
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ledger.append(
            dict(
                step=i + 1,
                epoch=epoch,
                indices=indices,
                starts=starts,
                pair_nats=pair.item(),
                visible_nats=optical.item(),
                visible_events=int(((batch[3] >= 0) & (batch[0] >= 0)).sum().item()),
            )
        )
        elapsed = used + monotonic() - start
        limit = elapsed >= 1140
        if (i + 1) % per_epoch == 0 or (i + 1) % 128 == 0 or stop or limit:
            checkpoint(
                checkfile,
                dict(
                    binding=binding,
                    model=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                    step=i + 1,
                    ledger=ledger,
                    elapsed=elapsed,
                ),
            )
            print(
                "checkpoint", i + 1, len(schedule_rows), round(elapsed, 1), flush=True
            )
        if stop or limit:
            raise SystemExit("Incomplete bounded fit; checkpoint retained")
    if not all(
        s["step"].item() == len(ledger) for s in optimizer.state.values()
    ) or len(optimizer.state) != len(list(net.parameters())):
        raise ValueError("Incomplete terminal optimizer")
    return (
        net.cpu().eval(),
        ledger,
        dict(
            **binding,
            resumed_at_step=resumed,
            seconds_charged=used + monotonic() - start,
        ),
    )


def publish(net, bank, ledger, info, data):
    write_json(MODEL / "labels.json", bank.labels)
    with gzip.open(MODEL / "exemplars.bin.gz", "wb") as f:
        for label in bank.labels:
            f.write(bank.exemplars[label])
    bank.counts.save(MODEL / "counts.json.gz")
    save_file(net.state_dict(), str(MODEL / "writer.safetensors"))
    with gzip.open(MODEL / "training.jsonl.gz", "wt") as f:
        for r in ledger:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    paths = [
        "writer.safetensors",
        "labels.json",
        "exemplars.bin.gz",
        "counts.json.gz",
        "training.jsonl.gz",
    ]
    group = resource_group()
    result = dict(
        **info,
        files={s: digest(MODEL / s) for s in paths},
        classes=len(bank.labels),
        groups=len(bank.ids),
        positions=bank.n_positions,
        distinct_training_crops=len(bank.tiles),
        legal_pairs=sum(len(r[2]) for r in bank.rows),
        epochs=EPOCHS,
        optimizer_steps=len(ledger),
        group_presentations=sum(len(r["starts"]) for r in ledger),
        visible_label_events=sum(r["visible_events"] for r in ledger),
        seed=SEED,
        parameters=sum(x.numel() for x in net.parameters()),
        terminal_sha256=state_hash(net),
        resources=group,
        peak_cuda_allocated=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved=torch.cuda.max_memory_reserved(),
    )
    where = MODEL / "fit_replay"
    where.mkdir(exist_ok=True)
    m = bank.rows[0][2][0]
    source = data.pixels(bank.first_bits, m)
    (where / "source.png").write_bytes(source)
    restored = gap.PairWriter(net, bank.labels, bank.exemplars, bank.counts)
    torch.set_num_threads(1)
    timings = {}
    for mode in gap.MODES:
        now = monotonic()
        expected = restored.predict(source, m, mode)
        timings[mode] = monotonic() - now
        expected_png = expected.pop("png")
        if expected_png != data.reply([bank.exemplars[k] for k in expected["labels"]]):
            raise ValueError("Native output exemplar mismatch")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.write_obimd_pair",
                "--model",
                str(MODEL),
                "--mode",
                mode,
                "--source",
                str(where / "source.png"),
                "--mask",
                str(m),
                "--output",
                str(where / (mode + ".png")),
                "--trace",
                str(where / (mode + ".json")),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        if (where / (mode + ".png")).read_bytes() != expected_png or json.loads(
            (where / (mode + ".json")).read_bytes()
        ) != expected:
            raise ValueError("Independent process drift in " + mode)
    result.update(
        fit_replay=dict(
            source_id=bank.ids[0],
            mask=m,
            files={p.name: digest(p) for p in sorted(where.iterdir())},
            cpu_seconds_per_call=timings,
        )
    )
    write_json(MODEL / "fit.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-sha256", required=True)
    ap.add_argument("--dev-seal", nargs=2, metavar=("PATH", "SHA256"), required=True)
    ap.add_argument("--test-seal", nargs=2, metavar=("PATH", "SHA256"), required=True)
    args = ap.parse_args()
    from scripts.etym import obimd_gap_data as data

    pins = bind(data, args)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    group = resource_group()
    cpus, period = map(int, group["cpu.max"].split())
    cg = Path("/sys/fs/cgroup") / group["path"].lstrip("/")
    if (
        int(group["memory.max"]) > 5 * (1 << 30)
        or cpus > 2 * period
        or int((cg / "memory.swap.max").read_text()) != 0
    ):
        raise ValueError("Expected bounded two-CPU, 5-GiB, no-swap cgroup")
    WORK.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as owner, signal_flag() as stop:
        fcntl.flock(owner, fcntl.LOCK_NB | fcntl.LOCK_EX)
        if (MODEL / "fit.json").exists():
            raise SystemExit("Terminal fit exists")
        start = monotonic()
        with gpu_claim():
            bank = Bank(data.train_sequences(), data.exemplars(), "cuda")
            prep = monotonic() - start
            net, ledger, info = train(bank, pins, stop, start)
            info["preparation_seconds"] = prep
            publish(net, bank, ledger, info, data)
    print("fit.json", digest(MODEL / "fit.json"), flush=True)


if __name__ == "__main__":
    main()
