"""Matched headword–definition breadth fits with original pictured usage rehearsal."""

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
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, process_time, sleep

import torch

from ilm.visual_lm import usage_writer as motor
from scripts.etym import prepare_kaikki_chinese_senses as data
from scripts.etym import visual_usage_lexicon as lex
from scripts.train_visual_cue_writer import (
    encode,
    resource_group,
    signal_flag,
    state_hash,
)
from scripts.train_visual_usage import Cycle

ROOT = data.ROOT
BASE = ROOT / "models/visual_usage_writer"
MODEL = ROOT / "models/visual_dictionary_writer"
WORK = ROOT / "artifacts/visual_dictionary_writer"
ARMS = ("broad", "repeated")
OLD, TOTAL, USAGES = 27583, 158173, 36808
SEED, STEPS, BUDGET = 20261209, 4120, 45 * 60
hashfile = data.native.hashfile
FILES = {
    "training.jsonl.gz",
    "writer.safetensors",
    "architecture.json",
    "ink.bin.gz",
    "output.json",
}


def read_json(path):
    return json.loads(path.read_bytes())


def authenticate():
    pins = {
        "references/visual_dictionary_writer_protocol.md": "145e7d89d3fa6f84957effdc36b849c5d953ef132cee4344a8c90b0c3a91ca2f",
        "references/visual_dictionary_writer_assessment_protocol.md": "741d34a4ecd9b4058c5e75468c5aa0fc3ea1ff92f218cf6aa245508573965175",
        "references/evidence/visual_dictionary_assessment/reservation.json": "c79c40baa9ab78bad4269e706efc5b7e8e9c00987d0eb63afced6e655a50100a",
        str(
            lex.PREP.relative_to(ROOT)
        ): "becc6375fcfcd72ca46a350fa9fc18ff1c9ec80e27db0db8f80e5b7f9be07609",
        str(
            data.RECEIPT.relative_to(ROOT)
        ): "a11b077d573da40ebf6fd09eabcf87b5a4466a64c59fe074902b0233bd5d06b0",
        str(
            lex.EXTRA.relative_to(ROOT)
        ): "52bb74b4f335f0e04c7b95adfe17723504951461d9654b16be735e0cd1c6d1b4",
        "scripts/etym/visual_usage_lexicon.py": "8927092ffee4a7f7de1d94156e8e56d9c6db6f92cf573484fdd481987445758a",
        "models/visual_usage_writer/fit.json": "dfd2fb838a013b3a520aa0fc7c6e78e6ed95fbe2fd31ccc29fe705f889b03401",
    }
    fit = read_json(BASE / "fit.json")
    for name, expected in fit["pins"].items():
        if Path(name).is_absolute() and name.endswith(
            "/" + str(data.RECEIPT.relative_to(ROOT))
        ):
            name = str(data.RECEIPT.relative_to(ROOT))
        pins[name] = expected
    for name, expected in fit["files"].items():
        pins[str((BASE / name).relative_to(ROOT))] = expected
    prep = read_json(data.RECEIPT)
    for name in (
        "train.jsonl.gz",
        "train.senses.jsonl.gz",
        "characters.json",
        "tiles.bin.gz",
    ):
        pins[str((data.PUBLIC / name).relative_to(ROOT))] = prep["files"][name]
    for path in (
        __file__,
        data.__file__,
        data.native.__file__,
        "scripts/train_visual_cue_writer.py",
        "scripts/write_visual_usage.py",
    ):
        path = Path(path).resolve()
        pins[str(path.relative_to(ROOT))] = hashfile(path)
    for name, expected in pins.items():
        if hashfile(ROOT / name) != expected:
            raise ValueError(f"Binding differs: {name}")
    return pins


def schedule(dictionary_size, usage_size, presentations=TOTAL, batch=48):
    dictionary, usage = Cycle(range(dictionary_size)), Cycle(range(usage_size))
    dict_rng, usage_rng = random.Random(SEED), random.Random(SEED + 1)
    result = []
    for i, offset in enumerate(range(0, presentations, batch), 1):
        result.append(
            (
                "dictionary",
                dictionary.take(min(batch, presentations - offset), dict_rng),
            )
        )
        if i % 4 == 0:
            result.append(("usage", usage.take(batch, usage_rng)))
    return result


def rate(step):
    if step <= 160:
        return 0.00015 * step / 160
    return (
        0.000015 + 0.000135 * (1 + math.cos(math.pi * (step - 160) / (STEPS - 160))) / 2
    )


class Bank:
    def __init__(self, arm):
        self.inv = motor.Inventory.load(BASE)
        keys, palette = data._keys(), data.palette()
        self.rows = {}
        self.metrics = {}
        self.census = {}
        self.addresses = {}
        dictionary = list(lex.old_rows())
        if arm == "broad":
            dictionary.extend(lex.read_rows(lex.EXTRA))
        usage = list(data.native.read_rows(data.PUBLIC / "train.jsonl.gz"))
        if (len(dictionary), len(usage)) != (TOTAL if arm == "broad" else OLD, USAGES):
            raise ValueError("Incomplete TRAIN roster")
        chars = set()
        for rows, fields in [
            (dictionary, ("head", "gloss")),
            (usage, ("head", "example", "gloss")),
        ]:
            for row in rows:
                for field in fields:
                    chars.update(row[field])
        self.inv.add((keys[c] for c in chars), palette)
        ids = {c: self.inv.ids[keys[c]] for c in chars}
        supported = set(self.inv.output)
        for kind, records in (("dictionary", dictionary), ("usage", usage)):
            ordered = sha256()
            rows, counts = [], []
            heads, glosses, inputs, unknown, escapes = set(), set(), set(), set(), set()
            for row in records:
                h = data.encode(row["head"], ids)
                x = data.encode(row["example"], ids) if kind == "usage" else ()
                src = motor.source(h, x)
                gloss = data.encode(row["gloss"], ids)
                target = (*gloss, motor.END)
                if max(len(src), len(target)) > motor.Config.max_len:
                    raise ValueError(
                        "A complete TRAIN string exceeds the original position bank"
                    )
                new = [i for i in src if i >= self.inv.num_train]
                other = [i for i in gloss if i not in supported]
                rows.append((src, target))
                counts.append(
                    (
                        len(src),
                        len(target),
                        len(new),
                        int(bool(new)),
                        len(other),
                        int(bool(other)),
                    )
                )
                heads.add(h)
                inputs.add(src)
                glosses.add(gloss)
                unknown.update(new)
                escapes.update(other)
                ordered.update(encode([row.get("id"), row["loc"]]))
            self.rows[kind], self.metrics[kind] = rows, counts
            self.addresses[kind] = ordered.hexdigest()
            self.census[kind] = dict(
                rows=len(rows),
                distinct_heads=len(heads),
                distinct_inputs=len(inputs),
                distinct_targets=len(glosses),
                new_source_shapes=len(unknown),
                unsupported_target_shapes=len(escapes),
            )
        self.schedule = schedule(len(dictionary), len(usage))
        self.schedule_sha = sha256(encode(self.schedule)).hexdigest()
        if len(self.schedule) != STEPS:
            raise ValueError("Schedule length differs")


COUNTS = (
    "source_events",
    "target_events",
    "new_source_cells",
    "new_source_rows",
    "escape_target_cells",
    "escape_target_rows",
)


def geometry(metrics):
    lengths = list(zip(*metrics, strict=True))
    result = dict(zip(COUNTS, map(sum, lengths), strict=True))
    b, s, t = len(metrics), max(lengths[0]), max(lengths[1])
    result.update(
        rows=b,
        padded_source=b * s,
        padded_target=b * t,
        encoder_pairs=b * s * s,
        decoder_pairs=b * t * t,
        cross_pairs=b * s * t,
    )
    return result


def tensors(rows, device):
    src, tgt = zip(*rows, strict=True)
    return motor.pad(src, device), motor.pad(tgt, device)


@torch.inference_mode()
def probe(net, bank):
    net.eval()
    result = {}
    for kind, size in (("dictionary", OLD), ("usage", USAGES)):
        picked = [i * (size - 1) // 127 for i in range(128)]
        values = []
        for start in range(0, 128, 16):
            batch = [bank.rows[kind][i] for i in picked[start : start + 16]]
            total, count = net.costs(*tensors(batch, net.emb.weight.device))
            values.extend((total / count).tolist())
        result[kind] = sum(values) / len(values)
    net.train()
    return result


@contextmanager
def gpu_claim():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Expected physical GPU0 only")
    marker = ROOT / "artifacts/e66b_like_text/visual_priority.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    private = marker.with_suffix(f".{os.getpid()}.tmp")
    private.write_bytes(
        encode(dict(pid=os.getpid(), reason="Matched dictionary training"))
    )
    try:
        os.link(private, marker)
        with (ROOT / "artifacts/ilm_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            free = (
                int(
                    Path("/proc/meminfo")
                    .read_text()
                    .split("MemAvailable:")[1]
                    .split()[0]
                )
                * 1024
            )
            if min(free, shutil.disk_usage(WORK).free) < 24 * 2**30:
                raise RuntimeError("Insufficient shared reserve")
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
                sleep(2)
            else:
                raise RuntimeError("GPU0 has less than 20 GiB free")
            torch.cuda.set_per_process_memory_fraction(
                min(1, 22 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
            )
            yield
    finally:
        if marker.exists() and marker.samefile(private):
            marker.unlink()
        private.unlink(missing_ok=True)


def completed(arm, pins):
    path = MODEL / arm
    r = read_json(path / "fit.json")
    if (r["pins"], r["arm"], r["steps"]) != (pins, arm, STEPS) or set(
        r["files"]
    ) != FILES:
        raise ValueError("Unexpected terminal receipt")
    if any(hashfile(path / n) != h for n, h in r["files"].items()):
        raise ValueError("Terminal asset differs")
    return r


def train_arm(arm, pins, previous_seconds, stop):
    dest = MODEL / arm
    if dest.exists():
        return completed(arm, pins)
    started, cpu_start = monotonic(), process_time()
    bank = Bank(arm)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    net, _ = motor.Writer.load(BASE)
    initial_sha = state_hash(net)
    net.update_ink(bank.inv)
    net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=rate(1), weight_decay=0.01)
    checkpoint = WORK / f"{arm}.pt"
    bind = dict(
        arm=arm,
        pins=pins,
        initial_sha256=initial_sha,
        schedule_sha256=bank.schedule_sha,
    )
    prior_time, prior_cpu, resumed, initial = 0.0, 0.0, None, None
    records = []
    peaks = {"allocated": 0, "reserved": 0}
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (
            ck["binding"] != bind
            or ck["step"] != len(ck["records"])
            or not 0 <= ck["step"] <= STEPS
        ):
            raise ValueError("Incompatible checkpoint")
        resumed = ck["step"]
        records = ck["records"]
        for n, row in enumerate(records):
            if (row["step"], row["kind"], row["indices"]) != (n + 1, *bank.schedule[n]):
                raise ValueError("Incomplete checkpoint ledger")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["gpu_rng"])
        initial, prior_time, prior_cpu, peaks = (
            ck["initial"],
            ck["seconds"],
            ck["cpu_seconds"],
            ck["peaks"],
        )
        del ck
    if previous_seconds + prior_time + monotonic() - started >= BUDGET:
        raise RuntimeError("Combined fit budget spent")
    if initial is None:
        initial = probe(net, bank)
    torch.cuda.reset_peak_memory_stats()
    before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for step in range(len(records) + 1, STEPS + 1):
        kind, indices = bank.schedule[step - 1]
        metrics = geometry([bank.metrics[kind][i] for i in indices])
        rows = [bank.rows[kind][i] for i in indices]
        lr = rate(step)
        for g in opt.param_groups:
            g["lr"] = lr
        before.record()
        src, target = tensors(rows, "cuda")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sums, counts = net.costs(src, target)
            objective = (sums / counts).mean()
        objective.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        after.record()
        after.synchronize()
        if int(counts.sum()) != metrics["target_events"]:
            raise ValueError("Native target counts disagree")
        elapsed = prior_time + monotonic() - started
        records.append(
            dict(
                step=step,
                kind=kind,
                indices=indices,
                **metrics,
                lr=lr,
                loss=float(objective.detach()),
                grad_norm=float(grad),
                cuda_ms=before.elapsed_time(after),
                seconds=elapsed,
            )
        )
        timeout = previous_seconds + elapsed >= BUDGET - 10
        if step % 128 == 0 or step == STEPS or stop or timeout:
            peaks["allocated"] = max(
                peaks["allocated"], torch.cuda.max_memory_allocated()
            )
            peaks["reserved"] = max(peaks["reserved"], torch.cuda.max_memory_reserved())
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    binding=bind,
                    step=step,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    records=records,
                    rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                    initial=initial,
                    seconds=elapsed,
                    cpu_seconds=prior_cpu + process_time() - cpu_start,
                    peaks=peaks,
                ),
                tmp,
            )
            tmp.replace(checkpoint)
            print(arm, step, round(elapsed, 2), flush=True)
        if stop or timeout:
            raise SystemExit("Interrupted after atomic checkpoint")
    final = probe(net, bank)
    totals = {kind: Counter() for kind in bank.rows}
    for row in records:
        totals[row["kind"]].update(
            {
                k: row[k]
                for k in (
                    *COUNTS,
                    "rows",
                    "padded_source",
                    "padded_target",
                    "encoder_pairs",
                    "decoder_pairs",
                    "cross_pairs",
                )
            }
        )
    with TemporaryDirectory(dir=MODEL) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        net.save(stage, bank.inv)
        with gzip.GzipFile(str(stage / "training.jsonl.gz"), "wb", mtime=0) as f:
            for row in records:
                f.write(encode(row))
        for n in ("architecture.json", "ink.bin.gz", "output.json"):
            if hashfile(stage / n) != hashfile(BASE / n):
                raise ValueError(
                    f"Changed original motor inventory or architecture: {n}"
                )
        restored, _ = motor.Writer.load(stage)
        terminal = state_hash(net)
        if state_hash(restored) != terminal:
            raise ValueError("Released CPU Writer differs from terminal fit")
        receipt = dict(
            **bind,
            steps=STEPS,
            seed=SEED,
            parameters=sum(p.numel() for p in net.parameters()),
            terminal_sha256=terminal,
            census=bank.census,
            address_sha256=bank.addresses,
            probe_initial=initial,
            probe_final=final,
            totals=totals,
            seconds=prior_time + monotonic() - started,
            cpu_seconds=prior_cpu + process_time() - cpu_start,
            cuda_seconds=sum(r["cuda_ms"] for r in records) / 1000,
            peak_gpu_bytes=peaks,
            host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            cgroup=resource_group(),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            cpu_threads=torch.get_num_threads(),
            gpu=torch.cuda.get_device_name(),
            torch_version=torch.__version__,
            resumed_from=resumed,
            checkpoint_interval=128,
            files={p.name: hashfile(p) for p in stage.iterdir()},
        )
        (stage / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(dest)
    return completed(arm, pins)


def comparison(pins, reports):
    broad, repeated = reports
    if (broad["initial_sha256"], broad["probe_initial"], broad["totals"]["usage"]) != (
        repeated["initial_sha256"],
        repeated["probe_initial"],
        repeated["totals"]["usage"],
    ):
        raise ValueError("Initial state, probe or usage exposures differ")
    streams = {}
    for arm, report in zip(ARMS, reports, strict=True):
        size = TOTAL if arm == "broad" else OLD
        expected = schedule(size, USAGES)
        if sha256(encode(expected)).hexdigest() != report["schedule_sha256"]:
            raise ValueError("Wrong schedule digest")
        draws = {"usage": [], "dictionary": []}
        with gzip.open(MODEL / arm / "training.jsonl.gz", "rt") as f:
            for i, (line, (kind, ids)) in enumerate(zip(f, expected, strict=True), 1):
                row = json.loads(line)
                if (
                    row["step"],
                    row["kind"],
                    row["indices"],
                    row["rows"],
                    row["lr"],
                ) != (i, kind, ids, len(ids), rate(i)):
                    raise ValueError("Terminal ledger differs from schedule")
                draws[kind].extend(ids)
        for kind, indices in draws.items():
            n = USAGES if kind == "usage" else size
            for offset in range(0, len(indices), n):
                part = indices[offset : offset + n]
                if len(set(part)) != len(part) or min(part) < 0 or max(part) >= n:
                    raise ValueError("Repeated or out-of-range index within shuffle")
        if len(draws["dictionary"]) != TOTAL or len(draws["usage"]) != 39552:
            raise ValueError("Incomplete streams")
        streams[arm] = sha256(encode(draws["usage"])).hexdigest()
    if streams["broad"] != streams["repeated"]:
        raise ValueError("Unmatched usage rehearsal")
    differences = {
        k: broad["totals"]["dictionary"][k] - v
        for k, v in repeated["totals"]["dictionary"].items()
    }
    return dict(
        pins=pins,
        fit_sha256={a: hashfile(MODEL / a / "fit.json") for a in ARMS},
        weights_sha256={
            a: r["files"]["writer.safetensors"] for a, r in zip(ARMS, reports)
        },
        steps_per_arm=STEPS,
        usage_schedule_sha256=streams["broad"],
        initial_sha256=broad["initial_sha256"],
        dictionary_presentations_per_arm=TOTAL,
        usage_presentations_per_arm=39552,
        dictionary_cycles_and_remainder={
            a: list(divmod(TOTAL, n)) for a, n in zip(ARMS, (TOTAL, OLD))
        },
        dictionary_broad_minus_repeated=differences,
        cuda_seconds_difference=broad["cuda_seconds"] - repeated["cuda_seconds"],
        seconds_total=sum(r["seconds"] for r in reports),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Verify both terminal releases on CPU"
    )
    args = parser.parse_args()
    pins = authenticate()
    if args.verify:
        r = comparison(pins, [completed(a, pins) for a in ARMS])
        if r != read_json(MODEL / "comparison.json"):
            raise ValueError("Comparison differs")
        print("Verified", hashfile(MODEL / "comparison.json"))
        return
    WORK.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    with (WORK / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reports = []
        with gpu_claim(), signal_flag() as stop:
            for arm in ARMS:
                reports.append(
                    train_arm(arm, pins, sum(r["seconds"] for r in reports), stop)
                )
                torch.cuda.empty_cache()
        result = comparison(pins, reports)
        path = MODEL / "comparison.json"
        if path.exists() and read_json(path) != result:
            raise ValueError("Conflicting comparison")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(path)
        print("Completed", hashfile(path), flush=True)


if __name__ == "__main__":
    main()
