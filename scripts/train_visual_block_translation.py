"""Fit the registered ordered English block codec and Chinese predictor on FIT only."""

import argparse
from collections import Counter
import fcntl
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from ilm.visual_lm import ordered_block_translation as block
from scripts.etym import visual_translation_partition as split
from scripts.train_visual_cue_writer import (
    encode,
    resource_group,
    signal_flag,
    state_hash,
)
from scripts.train_visual_translation_writer import gpu_claim
from scripts.write_visual_usage import ROOT

MODEL = ROOT / "models/visual_block_translation"
WORK = ROOT / "artifacts/visual_block_translation"
PARENT = ROOT / "models/visual_translation_writer/genuine"
RESERVE = (
    ROOT / "references/evidence/visual_ordered_translation_assessment/reservation.json"
)
EPOCHS, BUDGET = 8, 2700
H = split.H


def read(path):
    return json.loads(path.read_bytes())


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_bytes((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())
    temp.replace(path)


def bindings(reservation_sha):
    pins = {}

    def bind(path, expected=None):
        actual = H(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Input binding differs: {path}")
        pins[str(path.relative_to(ROOT))] = actual

    bind(
        ROOT / "references/visual_block_translation_protocol.md",
        "c49b0635809475d48d1e937abdd9139639e610dae33804269666f314d55c8f4a",
    )
    bind(
        ROOT / "references/visual_ordered_translation_assessment_protocol.md",
        "96b0517cda00d5243d70edb6a6fab0cff615de2d22828c23479523d911a5f1a1",
    )
    bind(RESERVE, reservation_sha)
    bind(
        ROOT / "references/evidence/fresh_translation_sources/preparation.json",
        "1e572e53d6aa9f6fe81eea322ddf8ac8c2b42fde0c22dd5394f0bed019d526ac",
    )
    bind(
        split.RECEIPT,
        "8a4607bbca31370e74cb2432198a1a64da6b5bcb0e807f49af6d8e5d47d91ff0",
    )
    part = read(split.RECEIPT)
    bind(Path(split.__file__), part["api_sha256"])
    bind(split.PUBLIC / "fit.ids.jsonl.gz", part["files"]["fit.ids.jsonl.gz"])
    bind(
        PARENT / "fit.json",
        "1f1b6c604c2eef758a2fd13be566c0284c3d84c9decbb0f0a41ae4308fd80215",
    )
    for name in (
        "writer.safetensors",
        "ink.bin.gz",
        "output.json",
        "architecture.json",
    ):
        bind(PARENT / name, read(PARENT / "fit.json")["files"][name])
    for f in (
        Path(__file__),
        Path(block.__file__),
        Path(block.glyph.__file__),
        ROOT / "scripts/train_visual_cue_writer.py",
        ROOT / "scripts/train_visual_translation_writer.py",
        ROOT / "ilm/visual_lm/translation_writer.py",
        ROOT / "scripts/write_visual_block_translation.py",
        ROOT / "scripts/write_visual_usage.py",
    ):
        bind(f.resolve())
    return pins


class Bank:
    def __init__(self, device):
        self.inv = block.glyph.Inventory.load(PARENT)
        keys = [
            block.glyph.key(self.inv.blobs[j - block.glyph.OFFSET])
            for j in self.inv.output
        ]
        if len(keys) != 120 or keys != sorted(keys):
            raise ValueError("Unexpected motor alphabet")
        index = {k: i + 1 for i, k in enumerate(keys)}
        self.classes = len(keys) + 1
        zh, en, weights, self.ids = [], [], [], []
        domains = Counter()
        for row in split.train():
            zh.append(self.inv.ids_of(row.zh))
            en.append(tuple(index[k] for k in row.en) + (0,))
            if len(zh[-1]) > block.CONFIG.max_len or len(en[-1]) > block.LIMIT + 1:
                raise ValueError("FIT row exceeds position bank")
            self.ids.append(row.id)
            weights.append(row.weight)
            domains[row.domain] += 1
        self.n = len(en)
        if (
            domains != {"kaikki": 28717, "tatoeba": 31181}
            or len(set(self.ids)) != self.n
        ):
            raise ValueError("FIT roster differs")
        self.src_len = np.array(list(map(len, zh)))
        self.length = np.array(list(map(len, en)))
        self.count = (self.length + 3) // 4
        source = np.zeros((self.n, self.src_len.max()), np.int16)
        targets = np.full((self.n, self.count.max(), 4), self.classes, np.uint8)
        counts = np.zeros(self.classes, np.int64)
        for i, (s, t) in enumerate(zip(zh, en)):
            source[i, : len(s)] = s
            targets[i].reshape(-1)[: len(t)] = t
            counts += np.bincount(t, minlength=self.classes)
        if (counts == 0).any() or counts.sum() != 1925020:
            raise ValueError("Incomplete physical classes or target events")
        self.counts = counts
        self.inverse = torch.tensor(
            np.append(1.0 / counts, 0), device=device, dtype=torch.float32
        )
        self.src = torch.from_numpy(source).to(device)
        self.target = torch.from_numpy(targets).to(device)
        self.weight = torch.tensor(weights, device=device, dtype=torch.float32)
        self.first = block.png(
            block.glyph.image_from_ink(
                [self.inv.blobs[j - block.glyph.OFFSET] for j in zh[0]]
            )
        )
        self.raw = block.optical_inputs(
            [self.inv.blobs[i - block.glyph.OFFSET] for i in self.inv.output], device
        )
        self.info = dict(
            rows=self.n,
            domains=dict(domains),
            events_per_epoch=int(self.length.sum()),
            blocks_per_epoch=int(self.count.sum()),
            fit_order_sha256=sha256(encode(self.ids)).hexdigest(),
            distinct_english_glyphs=len(keys),
            classes_including_eos=self.classes,
        )

    def batch(self, ids):
        s = self.src[ids, : self.src_len[ids].max()].long()
        t = self.target[ids, : self.count[ids].max()].long()
        return s, t, self.weight[ids]


def schedule(n, stage):
    size, seed = (128, 20261217) if stage == "codec" else (64, 20261219)
    batches = []
    for epoch in range(EPOCHS):
        order = list(range(n))
        random.Random(seed + epoch).shuffle(order)
        batches.extend(order[i : i + size] for i in range(0, n, size))
    return batches


def learning_rate(step, total, stage):
    warm, peak = (64, 0.001) if stage == "codec" else (256, 0.0004)
    if step <= warm:
        return peak * step / warm
    return peak * (
        0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
    )


def errors(logits, target, filler):
    ce = F.cross_entropy(
        logits.flatten(0, -2), target.flatten(), ignore_index=filler, reduction="none"
    ).reshape_as(target)
    valid = target != filler
    nll = ce.sum((1, 2)) / valid.sum((1, 2))
    return nll, ce, valid


def weighted(v, w):
    return (v * w).sum() / w.sum()


def codec_loss(codec, bank, t, w):
    codes = codec.codes(codec.optical(bank.raw), t)
    nll, ce, _ = errors(codec.logits(codes), t, bank.classes)
    balance = bank.inverse[t]
    balanced = (ce * balance).sum() / balance.sum()
    nll = weighted(nll, w)
    return nll + balanced, [nll, balanced], 0, 0


def exchange_mask(valid, step):
    eligible = valid[:, 1:].any(-1)
    draw = np.random.default_rng(20261220 + step).random(tuple(eligible.shape))
    return torch.as_tensor(draw < 0.25, device=valid.device) & eligible


def predict_bf16(net, src, history):
    with torch.autocast(device_type=src.device.type, dtype=torch.bfloat16):
        return net(src, history).float()


def predictor_loss(net, codec, features, bank, src, t, w, step, epoch):
    gold = codec.codes(features, t)
    history = gold[:, :-1]
    valid = t != bank.classes
    replaced, eligible = 0, 0
    if epoch > 1:
        with torch.no_grad():
            net.eval()
            proposal = predict_bf16(net, src, history)[:, :-1]
            net.train()
            emitted = block.canonical_events(
                codec.logits(proposal).argmax(-1), bank.classes
            )
            mask = exchange_mask(valid, step)
            replaced, eligible = int(mask.sum()), int(valid[:, 1:].any(-1).sum())
            history = torch.where(
                mask.unsqueeze(-1), codec.codes(features, emitted), history
            )
    proposal = predict_bf16(net, src, history)
    nll, _, _ = errors(codec.logits(proposal), t, bank.classes)
    legal = valid.any(-1)
    mse = ((proposal - gold).square().mean(-1) * legal).sum(-1) / legal.sum(-1)
    nll, mse = weighted(nll, w), weighted(mse, w)
    return nll + 2 * mse, [nll, mse], replaced, eligible


@torch.no_grad()
def reconstruction(codec, bank):
    features = codec.optical(bank.raw)
    tally = Counter()
    miss = []
    for i in range(0, bank.n, 128):
        ids = list(range(i, min(i + 128, bank.n)))
        _, t, _ = bank.batch(ids)
        pred = codec.logits(codec.codes(features, t)).argmax(-1)
        valid = t != bank.classes
        good = (pred == t) | ~valid
        whole = good.all(-1).all(-1)
        tally.update(
            cells=int(valid.sum()),
            correct_cells=int(((pred == t) & valid).sum()),
            blocks=int(valid.any(-1).sum()),
            correct_blocks=int((good.all(-1) & valid.any(-1)).sum()),
            correct_eos=int(((t == 0) & (pred == 0)).sum()),
            rows=len(ids),
            correct_rows=int(whole.sum()),
        )
        for j in (~whole).nonzero().flatten().tolist():
            locations = (~good[j]).flatten().nonzero().flatten().tolist()
            miss.append(
                dict(
                    id=bank.ids[i + j],
                    errors=[
                        [k, int(t[j].flatten()[k]), int(pred[j].flatten()[k])]
                        for k in locations
                    ],
                )
            )
    return dict(**tally, misses=miss)


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(stage, net, codec, bank, pins, remaining, stop):
    is_codec = stage == "codec"
    schedule_rows = schedule(bank.n, stage)
    total = len(schedule_rows)
    per_epoch = total // EPOCHS
    path = WORK / (stage + ".pt")
    initial = state_hash(net)
    binding = dict(
        pins=pins,
        initial_sha256=initial,
        schedule_sha256=sha256(encode(schedule_rows)).hexdigest(),
    )
    if not is_codec:
        binding["frozen_codec_sha256"] = state_hash(codec)
    records, used, peaks = [], 0.0, {"allocated": 0, "reserved": 0}
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.01, fused=True)
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["binding"] != binding or ck["step"] != len(ck["records"]):
            raise ValueError("Incompatible checkpoint")
        records, used, peaks = ck["records"], ck["seconds"], ck["peaks"]
        if [r["indices"] for r in records] != schedule_rows[: len(records)]:
            raise ValueError("Invalid restored ledger")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck
    resumed = len(records)
    start = monotonic()
    net.train()
    features = None if is_codec else codec.optical(bank.raw).detach()
    torch.cuda.reset_peak_memory_stats()
    for i in range(resumed, total):
        step, epoch, ids = i + 1, i // per_epoch + 1, schedule_rows[i]
        rate = learning_rate(step, total, stage)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        src, t, w = bank.batch(ids)
        if is_codec:
            loss, terms, used_blocks, eligible = codec_loss(codec, bank, t, w)
        else:
            loss, terms, used_blocks, eligible = predictor_loss(
                net, codec, features, bank, src, t, w, step, epoch
            )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        nll, aux = [float(x.detach()) for x in terms]
        elapsed = used + monotonic() - start
        records.append(
            dict(
                step=step,
                epoch=epoch,
                indices=ids,
                lr=rate,
                loss=float(loss.detach()),
                nll=nll,
                auxiliary=aux,
                grad_norm=float(norm),
                target_events=int(bank.length[ids].sum()),
                blocks=int(bank.count[ids].sum()),
                eligible_predecessors=eligible,
                replaced_predecessors=used_blocks,
                weight_sum=float(w.double().sum()),
                seconds=elapsed,
            )
        )
        timeout = elapsed >= remaining - 15
        if step % 128 == 0 or step == total or stop or timeout:
            peaks["allocated"] = max(
                peaks["allocated"], torch.cuda.max_memory_allocated()
            )
            peaks["reserved"] = max(peaks["reserved"], torch.cuda.max_memory_reserved())
            checkpoint(
                path,
                dict(
                    binding=binding,
                    step=step,
                    seconds=elapsed,
                    peaks=peaks,
                    records=records,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
            )
            print(stage, step, total, round(elapsed, 1), flush=True)
        if stop or timeout:
            raise SystemExit(
                "Resumable checkpoint retained at interruption or time limit"
            )
    for e in range(EPOCHS):
        segment = records[e * per_epoch : (e + 1) * per_epoch]
        if sorted(j for r in segment for j in r["indices"]) != list(range(bank.n)):
            raise ValueError("Incomplete epoch coverage")
    if not is_codec and state_hash(codec) != binding["frozen_codec_sha256"]:
        raise ValueError("Frozen English codec changed during prediction")
    if any(p["step"].item() != total for p in opt.state.values()) or len(
        opt.state
    ) != len(list(net.parameters())):
        raise ValueError("Incomplete terminal optimizer state")
    report = dict(
        **binding,
        stage=stage,
        terminal_sha256=state_hash(net),
        parameters=sum(p.numel() for p in net.parameters()),
        steps=total,
        epochs=EPOCHS,
        presentations=EPOCHS * bank.n,
        cohort=bank.info,
        resumed_from=resumed,
        seconds=used + monotonic() - start,
        cgroup=resource_group(),
        rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        threads=torch.get_num_threads(),
        gpu=torch.cuda.get_device_name(),
        peak_gpu_bytes=peaks,
        torch_version=torch.__version__,
    )
    for k in (
        "target_events",
        "blocks",
        "eligible_predecessors",
        "replaced_predecessors",
    ):
        report[k] = sum(r[k] for r in records)
    return report, records


def write_stage(stage, net, report, records):
    name = stage + ".safetensors"
    with TemporaryDirectory(dir=MODEL) as tmp:
        tmp = Path(tmp)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
            str(tmp / name),
        )
        ledger = stage + "_training.jsonl.gz"
        with gzip.GzipFile(str(tmp / ledger), "wb", mtime=0) as f:
            for r in records:
                f.write(encode(r))
        for f in (name, ledger):
            (tmp / f).replace(MODEL / f)
        report["files"] = {f: H(MODEL / f) for f in (name, ledger)}


def verify_files(receipt):
    for name, digest in receipt["files"].items():
        if Path(name).name != name or H(MODEL / name) != digest:
            raise ValueError(f"Changed model release file: {name}")


def replay(raw):
    directory = MODEL / "fit_replay"
    directory.mkdir(exist_ok=True)
    (directory / "source.png").write_bytes(raw)
    run = [
        sys.executable,
        "-m",
        "scripts.write_visual_block_translation",
        "--model",
        str(MODEL),
        "--source",
        str(directory / "source.png"),
        "--output",
        str(directory / "answer.png"),
        "--trace",
        str(directory / "trace.json"),
        "--blocks",
        str(directory / "blocks.npy"),
    ]
    subprocess.run(run, check=True, capture_output=True)
    rt = block.BlockTranslator.load(MODEL)
    result = rt.generate(raw)
    trace = read(directory / "trace.json")
    if (
        (directory / "answer.png").read_bytes() != result["png"]
        or not np.array_equal(np.load(directory / "blocks.npy"), result["blocks"])
        or any(trace[k] != result[k] for k in ("stop", "length", "choices"))
    ):
        raise ValueError("Fresh CPU process differs")
    return {p.name: H(p) for p in sorted(directory.iterdir())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reservation-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    WORK.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    with (WORK / "owner.lock").open("a") as f, signal_flag() as stop:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = monotonic()
        pins = bindings(args.reservation_sha256)
        if (MODEL / "fit.json").exists():
            report = read(MODEL / "fit.json")
            if report["pins"] != pins:
                raise ValueError("Conflicting terminal release")
            verify_files(report)
            return
        with gpu_claim():
            bank = Bank("cuda")
            prep = monotonic() - start
            torch.manual_seed(20261216)
            codec = block.EnglishCodec(bank.classes).cuda()
            cf = MODEL / "codec_fit.json"
            if cf.exists():
                cr = read(cf)
                if cr["pins"] != pins:
                    raise ValueError("Incompatible codec publication")
                verify_files(cr)
                codec.load_state_dict(load_file(str(MODEL / "codec.safetensors")))
            else:
                cr, records = fit(
                    "codec", codec, codec, bank, pins, BUDGET - prep, stop
                )
                cr["reconstruction"] = reconstruction(codec.eval(), bank)
                write_stage("codec", codec, cr, records)
                write_json(cf, cr)
            codec.eval().requires_grad_(False)
            if stop:
                raise SystemExit("Codec receipt retained before predictor start")
            torch.manual_seed(20261218)
            pred = block.Predictor(bank.inv)
            donor = load_file(str(PARENT / "writer.safetensors"))
            prefixes = ("emb.", "eye.", "pos.", "reader.")
            state = pred.state_dict()
            for k in state:
                if k.startswith(prefixes):
                    state[k] = donor[k]
            pred.load_state_dict(state)
            del state, donor
            pred.cuda()
            pr, records = fit(
                "predictor",
                pred,
                codec,
                bank,
                pins,
                BUDGET - cr["seconds"] - prep,
                stop,
            )
            pr["codec_fit_sha256"] = H(cf)
            pr["preparation_seconds"] = prep
            pr["restored_source_modules"] = list(prefixes)
            write_stage("predictor", pred, pr, records)
            pr["files"].update(cr["files"])
            bank.inv.save(MODEL)
            write_json(MODEL / "architecture.json", block.architecture())
            for name in (
                "codec_fit.json",
                "ink.bin.gz",
                "output.json",
                "architecture.json",
            ):
                pr["files"][name] = H(MODEL / name)
            first = bank.first
            del bank, codec, pred
        torch.set_num_threads(1)
        # Both CPU entry points use their normal transformer evaluation mode.
        torch.backends.mha.set_fastpath_enabled(True)
        pr["first_fit_replay"] = replay(first)
        pr["elapsed_this_invocation"] = monotonic() - start
        verify_files(pr)
        write_json(MODEL / "fit.json", pr)
        print("Verified terminal fit", H(MODEL / "fit.json"), flush=True)


if __name__ == "__main__":
    main()
