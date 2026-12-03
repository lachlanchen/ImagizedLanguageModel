"""Terminal, resumable matched native-cue fits using TRAIN supervision only."""

import argparse
from collections import Counter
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
import signal
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from torch.nn import functional as F

from ilm.visual_lm import usage_writer as original
from ilm.visual_lm.visual_cue_writer import CueWriter
from scripts import train_visual_usage as previous
from scripts.etym import prepare_kaikki_chinese_senses as data
from scripts.etym import audit_kaikki_translation_cues as cues
from scripts.etym import matched_cue_supervision as matched
from scripts.train_usage_planner import training_targets

ROOT = data.ROOT
BASE = ROOT / "models/visual_usage_writer"
MODEL = ROOT / "models/visual_cue_writer"
WORK = ROOT / "artifacts/visual_cue_writer"
STEPS, WARMUP, SEED = 2048, 100, 20261207
BUDGET = 45 * 60
ARMS = ("genuine", "exchanged")
hashfile = data.native.hashfile


def encode(obj):
    return (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()


def authenticated_inputs():
    pins = {
        "references/visual_cue_writer_protocol.md": "d176b50756e24c004284232add0f2020b53002156fc6cb45739ea37017a56ee0",
        "references/visual_cue_writer_assessment_protocol.md": "c8fff855c2a653da27728b28c466db8002f9692483aeaddd54f9e32f1d89d125",
        "references/evidence/visual_cue_assessment/reservation.json": "6a2ed7ae4a31e67fa4c8d1dddc5e4950e475e78913b04d72028628e8f0437857",
        "references/evidence/matched_cue_supervision/binding.json": "9db695ccbdd406bdd056d7302ed8a220c2d72ffddc93ca76ef43829478e71828",
        "references/evidence/kaikki_chinese_senses/preparation.json": cues.PREP_SHA,
        "models/visual_usage_writer/fit.json": "dfd2fb838a013b3a520aa0fc7c6e78e6ed95fbe2fd31ccc29fe705f889b03401",
        "references/kaikki_translation_cues_protocol.md": cues.REG_SHA,
        "references/evidence/kaikki_translation_cues/quality.json": matched.QUALITY_SHA,
    }
    bank = json.loads(matched.RECEIPT.read_bytes())
    for name, field in (
        ("pairs.jsonl.gz", "pair_source_sha256"),
        ("addresses.jsonl.gz", "address_source_sha256"),
        ("census.json", "cue_bank_sha256"),
    ):
        pins[str((cues.PUBLIC / name).relative_to(ROOT))] = bank[field]
    pins["scripts/etym/matched_cue_supervision.py"] = bank["adapter_sha256"]
    pins["scripts/etym/kaikki_cue_words.py"] = bank["cue_loader_sha256"]
    census = json.loads((cues.PUBLIC / "census.json").read_bytes())
    pins["references/evidence/kaikki_translation_cues/images.zip"] = census["files"][
        "images.zip"
    ]
    for name in ("train.jsonl.gz", "characters.json"):
        pins[str((data.PUBLIC / name).relative_to(ROOT))] = json.loads(
            data.RECEIPT.read_bytes()
        )["files"][name]
    base = json.loads((BASE / "fit.json").read_bytes())
    for n, h in base["files"].items():
        pins[str((BASE / n).relative_to(ROOT))] = h
    for name in ("scripts/train_visual_usage.py", "ilm/visual_lm/usage_writer.py"):
        pins[name] = base["pins"][name]
    for name in (
        "scripts/train_visual_cue_writer.py",
        "ilm/visual_lm/visual_cue_writer.py",
        "scripts/train_usage_planner.py",
        "scripts/etym/prepare_kaikki_chinese_senses.py",
        "scripts/etym/audit_kaikki_translation_cues.py",
    ):
        pins[name] = hashfile(ROOT / name)
    for path, h in pins.items():
        if hashfile(ROOT / path) != h:
            raise ValueError(f"Changed training binding {path}")
    return pins


class Bank:
    def __init__(self, inv):
        rows = list(data.train())
        if len(rows) != 36808:
            raise ValueError("Incomplete TRAIN roster")
        spans, importance, _, _ = training_targets(
            rows,
            data.native.read_rows(data.PUBLIC / "train.jsonl.gz"),
            data.native.read_rows(cues.PUBLIC / "addresses.jsonl.gz"),
            data.native.read_rows(cues.PUBLIC / "pairs.jsonl.gz"),
        )
        broad = {
            i: r["gloss"][s[0] : s[1]]
            for i, (r, s, w) in enumerate(zip(rows, spans, importance, strict=True))
            if w == 2
        }
        side = matched.load().rows
        ordered = {w for w in broad.values()} | {s.true_word for s in side}
        self.words = sorted(ordered)
        word_index = {w: i for i, w in enumerate(self.words)}
        ids = {r["id"]: i for i, r in enumerate(rows)}
        self.inputs = [
            original.source(inv.ids_of(r["head"]), inv.ids_of(r["example"]))
            for r in rows
        ]
        self.outputs = [(*inv.ids_of(r["gloss"]), original.END) for r in rows]
        self.broad = [
            word_index[broad[i]] if i in broad else -1 for i in range(len(rows))
        ]
        self.sides = []
        for i, s in enumerate(side):
            j = ids[s.row_id]
            if (
                (s.pair_index, s.side, s.weight) != (i // 2, i % 2, 1)
                or j in broad
                or (s.head, s.example, s.gloss)
                != (rows[j]["head"], rows[j]["example"], rows[j]["gloss"])
            ):
                raise ValueError("Invalid pair-to-rehearsal attachment")
            self.sides.append(
                (j, word_index[s.true_word], word_index[s.exchanged_word])
            )
        if (
            len(side) != 4180
            or len(broad) != 18425
            or any(
                a[1] != b[2] or a[2] != b[1] or a[1] == a[2]
                for a, b in zip(self.sides[::2], self.sides[1::2], strict=True)
            )
        ):
            raise ValueError("Unmatched cue supervision")
        self.schedule = schedule(len(rows), len(side) // 2)
        self.schedule_sha = sha256(encode(self.schedule)).hexdigest()

    def batch(self, kind, indices, arm):
        if kind == "rehearsal":
            return indices, [self.broad[i] for i in indices]
        selected = [self.sides[j] for i in indices for j in (2 * i, 2 * i + 1)]
        return [s[0] for s in selected], [
            s[1 if arm == "genuine" else 2] for s in selected
        ]


def schedule(n, npairs, steps=STEPS):
    rows, pairs = previous.Cycle(range(n)), previous.Cycle(range(npairs))
    rng = random.Random(SEED)
    return [
        ("rehearsal", rows.take(48, rng))
        if i % 2 == 0
        else ("paired", pairs.take(16, rng))
        for i in range(steps)
    ]


def loss(net, bank, ids, labels, coefficient):
    device = net.emb.weight.device
    src = original.pad([bank.inputs[i] for i in ids], device)
    tgt = original.pad([bank.outputs[i] for i in ids], device)
    mem, mask, logits = net.encode_with_cue(src)
    sums, counts = net.costs_with_memory(mem, mask, tgt)
    nll = (sums / counts).mean()
    idx = [i for i, v in enumerate(labels) if v >= 0]
    if idx:
        y = torch.tensor([labels[i] for i in idx], device=device)
        cue = F.cross_entropy(logits[idx].float(), y)
        hits = (logits[idx].argmax(-1) == y).sum()
    else:
        cue = nll.new_zeros(())
        hits = counts.new_zeros(())
    return nll + coefficient * cue, (nll, cue, hits, counts.sum())


@torch.inference_mode()
def probe(net, bank):
    net.eval()
    sums = 0.0
    right = Counter()
    for start in range(0, 128, 16):
        sample = bank.sides[start : start + 16]
        idx = [s[0] for s in sample]
        src = original.pad([bank.inputs[i] for i in idx], net.emb.weight.device)
        targets = original.pad([bank.outputs[i] for i in idx], net.emb.weight.device)
        mem, mask, logits = net.encode_with_cue(src)
        costs, n = net.costs_with_memory(mem, mask, targets)
        sums += float((costs / n).sum())
        top = logits.argmax(-1).tolist()
        for guess, (_, true, other) in zip(top, sample, strict=True):
            right["true"] += guess == true
            right["exchanged"] += guess == other
    net.train()
    return dict(
        rows=128,
        true_correct=right["true"],
        exchanged_correct=right["exchanged"],
        mean_gloss_nats=sums / 128,
    )


def state_hash(net):
    h = sha256()
    for name, t in sorted(net.state_dict().items()):
        h.update(encode([name, list(t.shape), str(t.dtype)]))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rate_scale(step):
    return (
        step / WARMUP
        if step <= WARMUP
        else 0.1
        + 0.9 * (1 + math.cos(math.pi * (step - WARMUP) / (STEPS - WARMUP))) / 2
    )


def resource_group():
    group = Path("/proc/self/cgroup").read_text().strip().split("0::")[-1]
    root = Path("/sys/fs/cgroup") / group.lstrip("/")
    return {
        "path": group,
        **{
            k: (root / k).read_text().strip()
            for k in ("memory.peak", "memory.max", "cpu.max")
            if (root / k).exists()
        },
    }


def completed(path, pins, arm, bank):
    r = json.loads((path / "fit.json").read_bytes())
    if (r["pins"], r["arm"], r["steps"], r["schedule_sha256"]) != (
        pins,
        arm,
        STEPS,
        bank.schedule_sha,
    ):
        raise ValueError("Incomplete or incompatible terminal fit")
    names = {
        "writer.safetensors",
        "architecture.json",
        "output.json",
        "ink.bin.gz",
        "cue_words.json",
        "training.jsonl.gz",
    }
    if set(r["files"]) != names or any(
        hashfile(path / n) != h for n, h in r["files"].items()
    ):
        raise ValueError("Changed terminal files")
    return r


def train_arm(arm, bank, inv, pins, used, stop):
    dest = MODEL / arm
    if dest.exists():
        return completed(dest, pins, arm, bank)
    started = monotonic()
    checkpoint = WORK / (arm + ".pt")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    net = CueWriter.from_parent(BASE, inv, bank.words)
    initial_sha = state_hash(net)
    net.cuda().train()
    groups = [
        {
            "params": [
                p for n, p in net.named_parameters() if n.startswith("cue_") == is_new
            ],
            "lr": peak,
        }
        for is_new, peak in ((False, 0.00015), (True, 0.0008))
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    checked = 0
    records = []
    elapsed = 0.0
    initial = None
    resumed_from = None
    if checkpoint.exists():
        ck = torch.load(checkpoint, weights_only=False, map_location="cpu")
        if (ck["arm"], ck["pins"], ck["schedule_sha256"], ck["initial_sha256"]) != (
            arm,
            pins,
            bank.schedule_sha,
            initial_sha,
        ):
            raise ValueError("Checkpoint provenance differs")
        checked = resumed_from = ck["step"]
        records = ck["records"]
        if (
            len(records) != checked
            or not 0 <= checked <= STEPS
            or ck["next_schedule_index"] != checked
        ):
            raise ValueError("Incomplete optimizer ledger")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["gpu_rng"])
        initial, elapsed = ck["initial"], ck["seconds"]
        del ck
    if used + elapsed >= BUDGET:
        raise SystemExit("Registered joint fit budget exhausted")
    if initial is None:
        initial = probe(net, bank)
    torch.cuda.reset_peak_memory_stats()
    for step in range(checked + 1, STEPS + 1):
        kind, draw = bank.schedule[step - 1]
        ids, labels = bank.batch(kind, draw, arm)
        rates = [peak * rate_scale(step) for peak in (0.00015, 0.0008)]
        for group, lr in zip(opt.param_groups, rates, strict=True):
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            objective, metrics = loss(
                net, bank, ids, labels, 1 if kind == "paired" else 0.4
            )
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        nll, ce, hits, events = metrics
        seconds = elapsed + monotonic() - started
        records.append(
            dict(
                step=step,
                kind=kind,
                draw=draw,
                source_indices=ids,
                labels=labels,
                loss=float(objective.detach()),
                gloss_nll=float(nll.detach()),
                cue_ce=float(ce.detach()),
                correct_cues=int(hits),
                labelled=sum(i >= 0 for i in labels),
                events=int(events),
                rates=rates,
                grad_norm=float(norm),
                seconds=seconds,
            )
        )
        timed_out = used + seconds >= BUDGET - 5
        if step % 64 == 0 or stop or timed_out:
            temp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    pins=pins,
                    arm=arm,
                    initial_sha256=initial_sha,
                    schedule_sha256=bank.schedule_sha,
                    step=step,
                    next_schedule_index=step,
                    initial=initial,
                    seconds=seconds,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                    records=records,
                ),
                temp,
            )
            temp.replace(checkpoint)
            print(arm, step, round(seconds, 2), flush=True)
        if stop or timed_out:
            raise SystemExit("Matching arm checkpointed due to interruption or budget")
    final = probe(net, bank)
    with TemporaryDirectory(dir=MODEL) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        net.save(stage, inv)
        with gzip.GzipFile(str(stage / "training.jsonl.gz"), "wb", mtime=0) as f:
            for r in records:
                f.write(encode(r))
        receipt = dict(
            arm=arm,
            steps=STEPS,
            seed=SEED,
            probe_initial=initial,
            probe_final=final,
            pins=pins,
            initial_sha256=initial_sha,
            schedule_sha256=bank.schedule_sha,
            parameters=sum(p.numel() for p in net.parameters()),
            cue_surfaces=len(bank.words),
            labelled_exposures=sum(r["labelled"] for r in records),
            events=sum(r["events"] for r in records),
            seconds=elapsed + monotonic() - started,
            resumed_from=resumed_from,
            checkpoint_interval=64,
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            cpu_threads=torch.get_num_threads(),
            cgroup=resource_group(),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
            host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=torch.cuda.get_device_name(0),
            torch_version=torch.__version__,
            files={p.name: hashfile(p) for p in stage.iterdir()},
        )
        (stage / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(dest)
    return completed(dest, pins, arm, bank)


@contextmanager
def signal_flag():
    stop = []
    handlers = {
        sig: signal.signal(sig, lambda s, frame: stop.append(s))
        for sig in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        yield stop
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)


def comparison(pins, bank, reports):
    if (
        reports[0]["initial_sha256"] != reports[1]["initial_sha256"]
        or reports[0]["probe_initial"] != reports[1]["probe_initial"]
    ):
        raise ValueError("Arm initialization differs")
    total = Counter()
    with gzip.open(MODEL / ARMS[0] / "training.jsonl.gz", "rt") as a, gzip.open(
        MODEL / ARMS[1] / "training.jsonl.gz", "rt"
    ) as b:
        for step, (left, right) in enumerate(zip(a, b, strict=True), 1):
            x, y = json.loads(left), json.loads(right)
            kind, draw = bank.schedule[step - 1]
            for arm, row in zip(ARMS, (x, y), strict=True):
                ids, labels = bank.batch(kind, draw, arm)
                if (
                    row["step"],
                    row["kind"],
                    row["draw"],
                    row["source_indices"],
                    row["labels"],
                ) != (step, kind, draw, ids, labels):
                    raise ValueError("Mismatch in source/cue sampling")
            if any(x[k] != y[k] for k in ("rates", "events", "labelled")) or sorted(
                x["labels"]
            ) != sorted(y["labels"]):
                raise ValueError("Unmatched optimization/exposure")
            total["steps"] += 1
            total["target_events_per_arm"] += x["events"]
            total["cue_events_per_arm"] += x["labelled"]
            total[kind + "_examples_per_arm"] += len(x["source_indices"])
    if total["steps"] != STEPS:
        raise ValueError("Incomplete schedule")
    return dict(
        pins=pins,
        fit_sha256={a: hashfile(MODEL / a / "fit.json") for a in ARMS},
        initial_sha256=reports[0]["initial_sha256"],
        schedule_sha256=bank.schedule_sha,
        matched=dict(total),
        seconds_total=sum(r["seconds"] for r in reports),
    )


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    MODEL.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    with (WORK / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = authenticated_inputs()
        inv = original.Inventory.load(BASE)
        bank = Bank(inv)
        reports = []
        if all((MODEL / arm / "fit.json").exists() for arm in ARMS):
            reports = [completed(MODEL / a, pins, a, bank) for a in ARMS]
        else:
            with previous.gpu_claim(), signal_flag() as stop:
                for arm in ARMS:
                    reports.append(
                        train_arm(
                            arm,
                            bank,
                            inv,
                            pins,
                            sum(r["seconds"] for r in reports),
                            stop,
                        )
                    )
                    torch.cuda.empty_cache()
        result = comparison(pins, bank, reports)
        output = MODEL / "comparison.json"
        if output.exists() and json.loads(output.read_bytes()) != result:
            raise ValueError("Conflicting previous comparison")
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(output)
        print("Matched terminal fits", hashfile(output), flush=True)


if __name__ == "__main__":
    main()
