"""Fit and release two matched optical translators from an isolated bilingual FIT pack."""

import argparse
from collections import Counter, defaultdict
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
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import numpy as np
import torch

from ilm.visual_lm import usage_writer as motor
from ilm.visual_lm.translation_writer import AlignmentWriter, Translator
from scripts.etym import visual_translation_partition as data
from scripts.train_visual_cue_writer import (
    encode,
    resource_group,
    signal_flag,
    state_hash,
)

ROOT = data.corpus.ROOT
MODEL = ROOT / "models/visual_translation_writer"
WORK = ROOT / "artifacts/visual_translation_writer"
PROTO = ROOT / "references/visual_translation_writer_protocol.md"
ASSESS = ROOT / "references/visual_sentence_translation_assessment_protocol.md"
RESERVE = (
    ROOT / "references/evidence/visual_sentence_translation_assessment/reservation.json"
)
INDEX = MODEL / "fit_index.jsonl.gz"
ARMS = ("genuine", "permuted")
FILES = {
    "architecture.json",
    "writer.safetensors",
    "output.json",
    "ink.bin.gz",
    "training.jsonl.gz",
}
SEED, EPOCHS, BATCH, LIMIT = 20261212, 8, 64, 45 * 60
H = data.H


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def gpu_claim():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Expose only physical GPU0")
    marker = ROOT / "artifacts/e66b_like_text/visual_priority.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    tmp = marker.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(
        encode(
            dict(
                pid=os.getpid(),
                reason="Matched visual Chinese-English translation training",
            )
        )
    )
    try:
        os.link(tmp, marker)
        with (ROOT / "artifacts/ilm_gpu0.lock").open("a") as lock:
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
            if free_host < 24 * 2**30:
                raise RuntimeError("Insufficient shared host reserve")
            for _ in range(15):
                free_mib = int(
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
                if free_mib >= 20480:
                    break
                sleep(2)
            else:
                raise RuntimeError("Insufficient free GPU0 memory")
            torch.cuda.set_per_process_memory_fraction(
                min(1, 22 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
            )
            yield
    finally:
        if marker.exists() and marker.samefile(tmp):
            marker.unlink()
        tmp.unlink(missing_ok=True)


def authenticate(partition_sha, reservation_sha):
    pins = {}
    for path, digest in (
        (PROTO, "9cf8cbc113db8e5a109242bcdee06e3f617ce68a91bfd6fe8b7df96cbe11383c"),
        (ASSESS, "50ad26dd20cc23df4ed8adcbcd8d478662e311bc90a733a9decd13d47b5c9fe6"),
        (data.PROTOCOL, data.PROTOCOL_SHA),
        (data.RECEIPT, partition_sha),
        (RESERVE, reservation_sha),
        (data.corpus.OUT / "cache_result/complete.json", data.CACHE_SHA),
    ):
        if H(path) != digest:
            raise ValueError(f"Changed external binding {path}")
        pins[str(path.relative_to(ROOT))] = digest
    part = read(data.RECEIPT)
    for path in (
        data.PUBLIC / "fit.ids.jsonl.gz",
        data.PRIVATE / "fit.jsonl.gz",
        data.PRIVATE / "fit.tiles.gz",
    ):
        if H(path) != part["files"][path.name]:
            raise ValueError(f"Changed FIT pack {path}")
        # Only the public partition receipt is needed to authenticate private FIT payloads.
        if path.parent == data.PUBLIC:
            pins[str(path.relative_to(ROOT))] = H(path)
    if H(Path(data.__file__)) != part["api_sha256"]:
        raise ValueError("Changed partition API")
    for path in [
        __file__,
        data.__file__,
        data.cache.__file__,
        data.corpus.__file__,
        motor.__file__,
        "ilm/visual_lm/translation_writer.py",
        "scripts/write_visual_usage.py",
        "scripts/write_visual_translation.py",
        "scripts/train_visual_cue_writer.py",
    ]:
        path = Path(path).resolve()
        pins[str(path.relative_to(ROOT))] = H(path)
    return pins


def donors(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row.domain, row.weight].append(i)
    rng = random.Random(SEED + 1)
    result = list(range(len(rows)))
    for key in sorted(groups):
        indices = groups[key]
        rng.shuffle(indices)
        for a, b in zip(indices, indices[1:] + indices[:1], strict=True):
            result[a] = b
    return result


def schedule(n):
    order = []
    for e in range(EPOCHS):
        indices = list(range(n))
        random.Random(SEED + 2 + e).shuffle(indices)
        order.extend(indices[i : i + BATCH] for i in range(0, n, BATCH))
    return order


def lr(step, total):
    if step <= 256:
        return 0.0006 * step / 256
    return (
        0.00006 + 0.00054 * (1 + math.cos(math.pi * (step - 256) / (total - 256))) / 2
    )


class Bank:
    def __init__(self):
        rows = list(data.train())
        if not rows or len({r.id for r in rows}) != len(rows):
            raise ValueError("Empty or duplicated FIT IDs")
        self.n = len(rows)
        self.schedule = schedule(self.n)
        self.sha = sha256(encode(self.schedule)).hexdigest()
        self.domains = [r.domain for r in rows]
        self.donor = donors(rows)
        if sorted(self.donor) != list(range(self.n)):
            raise ValueError("Invalid donor permutation")
        palette = data.palette()
        surface = sorted({k for r in rows for k in r.en})
        keys = sorted({k for r in rows for k in r.zh} | set(surface))
        if set(keys) != set(palette):
            raise ValueError("FIT inventory mismatch")
        index = {k: i + motor.OFFSET for i, k in enumerate(keys)}
        self.inv = motor.Inventory(
            [palette[k] for k in keys], [index[k] for k in surface]
        )
        self.src = [self.inv.ids_of(r.zh) for r in rows]
        self.tgt = [(*self.inv.ids_of(r.en), motor.END) for r in rows]
        self.first_source = data.png(rows[0].zh, palette)
        if max(map(len, self.src)) > 128 or max(map(len, self.tgt)) > 193:
            raise ValueError(
                "Complete source or translation exceeds released cohort limits"
            )
        targets = data.fit_targets()
        self.weight = np.array([r.weight for r in rows], np.float32)
        self.label = np.array([r.teacher_index for r in rows], np.int64)
        self.vectors = np.empty((self.n, 1024), dtype=np.float32)
        self.cache_sha = sha256()
        addr = MODEL / "fit_index.tmp.gz"
        with addr.open("wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=3
        ) as stream:
            for i, row in enumerate(rows):
                d = self.donor[i]
                if rows[d].domain != row.domain or rows[d].weight != row.weight:
                    raise ValueError(
                        "Donor changes the weighted within-domain label marginal"
                    )
                stream.write(
                    encode(
                        dict(
                            id=row.id,
                            domain=row.domain,
                            component=row.component,
                            weight=row.weight,
                            teacher_index=row.teacher_index,
                            zh=row.zh,
                            en=row.en,
                            donor_index=d,
                        )
                    )
                )
                vec = targets[row.id]
                if (
                    vec.dtype != np.float32
                    or vec.shape != (1024,)
                    or abs(float(vec @ vec) - 1) > 2e-5
                ):
                    raise ValueError("Invalid cached unit vector")
                self.vectors[i] = vec
                self.cache_sha.update(vec.tobytes())
        if INDEX.exists() and H(INDEX) != H(addr):
            raise ValueError("Conflicting FIT target index")
        addr.replace(INDEX)
        self.info = dict(
            rows=self.n,
            domains=dict(Counter(self.domains)),
            distinct_source_surfaces=len(set(self.src)),
            distinct_target_surfaces=len(set(self.tgt)),
            distinct_cache_indices=len(set(self.label)),
            source_weight_sum=math.fsum(r.weight for r in rows),
            target_events=sum(map(len, self.tgt)),
            fixed_rows=sum(i == d for i, d in enumerate(self.donor)),
            same_vector_index=sum(
                int(self.label[i] == self.label[d]) for i, d in enumerate(self.donor)
            ),
            same_target_surface=sum(
                self.tgt[i] == self.tgt[d] for i, d in enumerate(self.donor)
            ),
            ordered_true_vector_sha256=self.cache_sha.hexdigest(),
            ink_shapes=len(keys),
            output_shapes=len(surface),
        )


def objectives(vector, assignment, label, weight, nll):
    # Compute cosines and log normalizers in float32 even inside bf16 training.
    with torch.autocast(vector.device.type, enabled=False):
        logits = (vector.float() @ assignment.float().T) / 0.07
        same = label[:, None] == label[None, :]
        ce = logits.logsumexp(1) - logits.masked_fill(~same, -torch.inf).logsumexp(1)
        cos = (vector.float() * assignment.float()).sum(1)
        terms = torch.stack((nll, 1 - cos, ce), dim=1)
        means = (terms * weight[:, None]).sum(0) / weight.sum()
        return means[0] + means[1] + 0.25 * means[2], means, cos


def batch(net, bank, ids, arm):
    dev = net.emb.weight.device
    assigned = ids if arm == "genuine" else [bank.donor[i] for i in ids]
    src = motor.pad([bank.src[i] for i in ids], dev)
    tgt = motor.pad([bank.tgt[i] for i in ids], dev)
    weight = torch.from_numpy(bank.weight[ids]).to(dev)
    labels = torch.from_numpy(bank.label[assigned]).to(dev)
    teachers = torch.from_numpy(bank.vectors[assigned]).to(dev)
    memory, mask, vector = net.context(src)
    sums, events = net.costs_with_memory(memory, mask, tgt)
    loss, terms, assigned_cos = objectives(
        vector, teachers, labels, weight, sums / events
    )
    return loss, terms, vector, assigned_cos, sums / events


@torch.inference_mode()
def probe(net, bank, arm):
    net.eval()
    ids = (
        [j * (bank.n - 1) // 127 for j in range(128)]
        if bank.n >= 128
        else list(range(bank.n))
    )
    points = []
    for i in range(0, len(ids), 16):
        ix = ids[i : i + 16]
        _, _, vector, assigned, nll = batch(net, bank, ix, arm)
        true = torch.from_numpy(bank.vectors[ix]).to(vector.device)
        points.extend(
            torch.stack((nll, assigned, (vector * true).sum(1)), dim=1).tolist()
        )
    net.train()
    means = np.average(points, axis=0, weights=bank.weight[ids])
    return dict(
        rows=len(ids),
        weighted_nll=float(means[0]),
        assigned_cosine=float(means[1]),
        true_cosine=float(means[2]),
    )


def restore_receipt(arm, pins, bank):
    d = MODEL / arm
    r = read(d / "fit.json")
    if (r["pins"], r["arm"], r["steps"], r["schedule_sha256"]) != (
        pins,
        arm,
        len(bank.schedule),
        bank.sha,
    ):
        raise ValueError("Incompatible fit receipt")
    if set(r["files"]) != FILES or any(H(d / k) != v for k, v in r["files"].items()):
        raise ValueError("Terminal asset digest differs")
    return r


def train_arm(arm, pins, bank, used, stop):
    dest = MODEL / arm
    if dest.exists():
        return restore_receipt(arm, pins, bank)
    start = monotonic()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    net = AlignmentWriter(bank.inv)
    initial_sha = state_hash(net)
    params = sum(p.numel() for p in net.parameters())
    if not 5_000_000 <= params <= 10_000_000:
        raise ValueError(f"Unregistered parameter count {params}")
    net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.01)
    path = WORK / f"{arm}.pt"
    binding = dict(
        arm=arm, pins=pins, schedule_sha256=bank.sha, initial_sha256=initial_sha
    )
    records, prior_time, resumed, initial = [], 0.0, None, None
    peaks = dict(allocated=0, reserved=0)
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if (
            ck["binding"] != binding
            or ck["step"] != len(ck["records"])
            or not 0 <= ck["step"] <= len(bank.schedule)
        ):
            raise ValueError("Incompatible checkpoint")
        records = ck["records"]
        for i, row in enumerate(records):
            if row["step"] != i + 1 or row["indices"] != bank.schedule[i]:
                raise ValueError("Checkpoint ledger differs")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        prior_time, resumed, initial, peaks = (
            ck["seconds"],
            ck["step"],
            ck["initial"],
            ck["peaks"],
        )
        del ck
    if used + prior_time + monotonic() - start >= LIMIT:
        raise RuntimeError("Joint 45-minute budget exhausted")
    if initial is None:
        initial = probe(net, bank, arm)
    total = len(bank.schedule)
    per_epoch = math.ceil(bank.n / BATCH)
    torch.cuda.reset_peak_memory_stats()
    before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(len(records), total):
        ids = bank.schedule[i]
        step = i + 1
        rate = lr(step, total)
        opt.param_groups[0]["lr"] = rate
        before.record()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, terms, *_ = batch(net, bank, ids, arm)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        after.record()
        after.synchronize()
        nll, cos_loss, contrast = terms.detach().tolist()
        elapsed = prior_time + monotonic() - start
        rec = dict(
            step=step,
            epoch=i // per_epoch + 1,
            indices=ids,
            domains=dict(Counter(bank.domains[j] for j in ids)),
            weight_sum=float(bank.weight[ids].sum(dtype=np.float64)),
            target_events=sum(len(bank.tgt[j]) for j in ids),
            lr=rate,
            loss=float(loss.detach()),
            nll=nll,
            assigned_cosine=1 - cos_loss,
            contrast=contrast,
            grad_norm=float(grad),
            cuda_ms=before.elapsed_time(after),
            seconds=elapsed,
        )
        records.append(rec)
        timeout = used + elapsed >= LIMIT - 10
        if step % 128 == 0 or step == total or stop or timeout:
            peaks["allocated"] = max(
                peaks["allocated"], torch.cuda.max_memory_allocated()
            )
            peaks["reserved"] = max(peaks["reserved"], torch.cuda.max_memory_reserved())
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    binding=binding,
                    step=step,
                    seconds=elapsed,
                    initial=initial,
                    peaks=peaks,
                    records=records,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
                tmp,
            )
            tmp.replace(path)
            print(arm, step, total, round(elapsed, 2), flush=True)
        if stop or timeout:
            raise SystemExit(
                "Atomic checkpoint retained at interruption or registered budget limit"
            )
    final = probe(net, bank, arm)
    with TemporaryDirectory(dir=MODEL) as tmp:
        stage = Path(tmp) / "arm"
        stage.mkdir()
        net.save(stage, bank.inv)
        with gzip.GzipFile(str(stage / "training.jsonl.gz"), "wb", mtime=0) as stream:
            for row in records:
                stream.write(encode(row))
        terminal_sha = state_hash(net)
        if state_hash(AlignmentWriter.load(stage)[0]) != terminal_sha:
            raise ValueError("CPU restore differs")
        report = dict(
            **binding,
            terminal_sha256=terminal_sha,
            parameters=params,
            epochs=EPOCHS,
            steps=total,
            cohort=bank.info,
            presentations=EPOCHS * bank.n,
            target_events=sum(r["target_events"] for r in records),
            resumed_from=resumed,
            seconds=prior_time + monotonic() - start,
            cuda_seconds=sum(r["cuda_ms"] for r in records) / 1000,
            peak_gpu_bytes=peaks,
            cgroup=resource_group(),
            rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            device=torch.cuda.get_device_name(),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            threads=torch.get_num_threads(),
            torch_version=torch.__version__,
            probe_initial=initial,
            probe_final=final,
            files={p.name: H(p) for p in stage.iterdir()},
        )
        (stage / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(dest)
    return restore_receipt(arm, pins, bank)


def compare(pins, bank, reports):
    a, b = reports
    for k in (
        "initial_sha256",
        "target_events",
        "presentations",
        "parameters",
        "cohort",
        "schedule_sha256",
    ):
        if a[k] != b[k]:
            raise ValueError(f"Arms differ on matched quantity {k}")
    if a["target_events"] != EPOCHS * bank.info["target_events"]:
        raise ValueError("Incomplete translation exposure")
    per_epoch = math.ceil(bank.n / BATCH)
    with gzip.open(MODEL / ARMS[0] / "training.jsonl.gz", "rt") as left, gzip.open(
        MODEL / ARMS[1] / "training.jsonl.gz", "rt"
    ) as right:
        coverage = []
        for i, (l, r, expected) in enumerate(
            zip(left, right, bank.schedule, strict=True)
        ):
            x, y = json.loads(l), json.loads(r)
            if (
                x["step"] != i + 1
                or x["indices"] != expected
                or any(
                    x[k] != y[k]
                    for k in (
                        "step",
                        "epoch",
                        "indices",
                        "domains",
                        "weight_sum",
                        "target_events",
                        "lr",
                    )
                )
            ):
                raise ValueError("Unmatched update")
            coverage.extend(expected)
            if (i + 1) % per_epoch == 0:
                if sorted(coverage) != list(range(bank.n)):
                    raise ValueError("Incomplete epoch")
                coverage = []
    return dict(
        pins=pins,
        fit_sha256={k: H(MODEL / k / "fit.json") for k in ARMS},
        weights_sha256={
            k: r["files"]["writer.safetensors"] for k, r in zip(ARMS, reports)
        },
        initial_sha256=a["initial_sha256"],
        schedule_sha256=bank.sha,
        cohort=bank.info,
        steps_per_arm=len(bank.schedule),
        epochs_per_arm=EPOCHS,
        active_seconds_total=sum(r["seconds"] for r in reports),
    )


def fresh_replay(bank):
    dest = MODEL / "fit_replay"
    with TemporaryDirectory(dir=MODEL) as tmp:
        stage = Path(tmp) / "replay"
        stage.mkdir()
        (stage / "source.png").write_bytes(bank.first_source)
        for arm in ARMS:
            path = MODEL / arm
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.write_visual_translation",
                    "--model",
                    str(path),
                    "--source",
                    str(stage / "source.png"),
                    "--output",
                    str(stage / f"{arm}.png"),
                    "--trace",
                    str(stage / f"{arm}.json"),
                    "--mode",
                    "free",
                ],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            print("Fresh CPU process", arm, run.stdout.strip(), flush=True)
            t = Translator.load(path)
            state = t.condition(bank.first_source)
            raw, stop, length = t.free(state)
            np.save(stage / f"{arm}.npy", state.vector, allow_pickle=False)
            if raw != (stage / f"{arm}.png").read_bytes() or read(
                stage / f"{arm}.json"
            ) != dict(mode="free", stop=stop, length=length):
                raise ValueError("Fresh-process native replay differs")
        if dest.exists():
            if {p.name: H(p) for p in stage.iterdir()} != {
                p.name: H(p) for p in dest.iterdir()
            }:
                raise ValueError("Conflicting first FIT replay")
        else:
            stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition-sha256", required=True)
    parser.add_argument("--reservation-sha256", required=True)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with (WORK / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = monotonic()
        pins = authenticate(args.partition_sha256, args.reservation_sha256)
        bank = Bank()
        pins[str(INDEX.relative_to(ROOT))] = H(INDEX)
        prep = monotonic() - start
        reports = []
        with gpu_claim(), signal_flag() as stop:
            for arm in ARMS:
                reports.append(
                    train_arm(
                        arm, pins, bank, prep + sum(r["seconds"] for r in reports), stop
                    )
                )
                torch.cuda.empty_cache()
        result = compare(pins, bank, reports)
        torch.set_num_threads(1)
        fresh_replay(bank)
        result["first_fit_replay"] = {
            p.name: H(p) for p in (MODEL / "fit_replay").iterdir()
        }
        path = MODEL / "comparison.json"
        if path.exists() and read(path) != result:
            raise ValueError("Incompatible existing comparison")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(path)
        print("Released", H(path), flush=True)


if __name__ == "__main__":
    main()
