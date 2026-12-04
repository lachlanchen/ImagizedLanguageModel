"""Own the GPU0 translation cache; compare actual CPU/GPU vectors and verify its complete index."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
from time import monotonic, time

import numpy as np

from scripts.etym import cache_bilingual_sentence_targets as cache

PLAN = "250be92adbcc9c12160c7fd5450a890e34a1efd30086a4e633a0d1ebe4265773"
BUILDER = "308f4311b481992b6d986b7c351e6c17cd931cfbc6571efeb7b3ca00a0955578"
SERVER = "2455aa95608d9a0be9118bed7fb7206970f6a323697c505bef4669d749380990"
WORK = cache.DEFAULT
HOME_DIR = WORK / "translation"
PUBLIC = cache.corpus.OUT / "cache_plan"
H = cache.H
require = cache.require
dump = cache.corpus.dump


@contextmanager
def gpu_claim():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Expected only GPU0")
    marker = cache.ROOT / "artifacts/e66b_like_text/visual_priority.json"
    private = marker.with_suffix(f".{os.getpid()}.tmp")
    private.write_text(
        json.dumps(dict(pid=os.getpid(), reason="BGE-M3 translation-only TRAIN cache"))
    )
    try:
        os.link(private, marker)
        with (cache.ROOT / "artifacts/ilm_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
    finally:
        if marker.exists() and private.samefile(marker):
            marker.unlink()
        private.unlink(missing_ok=True)


def group():
    cg = Path("/proc/self/cgroup").read_text().split("0::")[-1].strip()
    return Path("/sys/fs/cgroup") / cg.lstrip("/")


def gpu_processes(server):
    pids = set(map(int, (group() / "cgroup.procs").read_text().split()))
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    owned = []
    for line in out.splitlines():
        pid, uuid, mem = (w.strip() for w in line.split(","))
        if int(pid) in pids and Path("/proc", pid, "exe").resolve() == server.resolve():
            owned.append(dict(pid=int(pid), gpu_uuid=uuid, memory_mib=int(mem)))
    return owned


def measure(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    an = np.linalg.norm(a, axis=1)
    bn = np.linalg.norm(b, axis=1)
    diff = a - b
    cos = np.sum(a * b, axis=1) / (an * bn)
    return [
        dict(
            cosine=float(c),
            max_abs=float(np.max(np.abs(d))),
            rms=float(np.sqrt(np.mean(d * d))),
            left_norm=float(x),
            right_norm=float(y),
        )
        for c, d, x, y in zip(cos, diff, an, bn, strict=True)
    ]


def accepted(rows):
    return all(
        r["cosine"] >= 0.999 and r["max_abs"] <= 0.015 and r["rms"] <= 0.002
        for r in rows
    )


def first_eight(deadline):
    model = cache.pilot.teacher()
    keys, texts, _ = cache.make_plan("translation")
    bound = cache.read_plan(WORK, "translation")[1]
    require(keys == bound and len(keys) == 45526, "Wrong source strings")
    folder = HOME_DIR / "backend_check"
    folder.mkdir(exist_ok=True)
    receipt = folder / "parity.json"
    if receipt.exists():
        saved = cache.json_file(receipt)
        require(
            saved["plan_sha256"] == PLAN
            and saved["keys"] == keys[:8]
            and accepted(saved["comparisons"])
            and all(H(folder / n) == h for n, h in saved["files"].items()),
            "Invalid previous preflight",
        )
        return saved
    arrays = {}
    seen = {}
    for device in ("cpu", "cuda"):
        settings = cache.Settings(device, 2, 16, cache.pilot.DEFAULT_SERVER)
        with cache.backend(
            settings, model, deadline, folder / (device + ".log")
        ) as embed:
            arrays[device] = cache.normalize(embed(texts[:8]))
            seen[device] = gpu_processes(settings.server)
            require(
                bool(seen[device]) == (device == "cuda"),
                "Unexpected GPU0 allocation in " + device,
            )
        np.save(folder / (device + ".npy"), arrays[device], allow_pickle=False)
    result = measure(arrays["cpu"], arrays["cuda"])
    info = dict(
        plan_sha256=PLAN,
        server_sha256=SERVER,
        model_sha256=cache.pilot.WEIGHT_SHA,
        keys=keys[:8],
        comparisons=result,
        tolerances=dict(min_cosine=0.999, max_abs=0.015, max_rms=0.002),
        gpu0_backend_observations=seen,
        vector_sha256={
            k: [sha256(row.tobytes()).hexdigest() for row in v]
            for k, v in arrays.items()
        },
        files={k + ".npy": H(folder / (k + ".npy")) for k in arrays},
    )
    dump(folder / "measured.json", info)
    require(accepted(result), "CPU vs CUDA parity outside tolerance")
    (folder / "measured.json").replace(receipt)
    print(
        "First eight verified",
        min(x["cosine"] for x in result),
        max(x["max_abs"] for x in result),
        flush=True,
    )
    return info


def audit(preflight, settings, t_start, observations):
    terminal = cache.verify(WORK, "translation")
    plan, keys = cache.read_plan(WORK, "translation")
    newly, strings, expected = cache.make_plan("translation")
    require(
        newly == keys
        and all(cache.hash_text(s) == k for s, k in zip(strings, keys, strict=True)),
        "Reconstructed key mismatch",
    )
    rows = list(cache.corpus.data.native.read_rows(HOME_DIR / "plan/rows.jsonl.gz"))
    require(
        rows == expected and len(rows) == len({r["id"] for r in rows}) == 60652,
        "Row index mismatch",
    )
    n = len(keys)
    usage = Counter(r["index"] for r in rows)
    require(
        set(usage) == set(range(n)) and all(r["table"] == "translation" for r in rows),
        "Unmapped or external vectors",
    )
    seals = cache.json_file(HOME_DIR / "complete.json")
    vhash = sha256()
    norms = []
    shard_hashes = {}
    for start, end in cache.intervals(n):
        d = HOME_DIR / "shards" / f"{start:07d}"
        a = np.load(d / "vectors.npy", mmap_mode="r", allow_pickle=False)
        require(
            a.shape == (end - start, 1024)
            and a.dtype == np.dtype("<f4")
            and np.isfinite(a).all(),
            "Invalid vector",
        )
        vhash.update(a.tobytes())
        norms.extend(np.linalg.norm(a.astype(np.float64), axis=1))
        shard_hashes[d.name] = H(d / "vectors.npy")
    first = np.load(HOME_DIR / "shards/0000000/vectors.npy", allow_pickle=False)[:8]
    vs = {
        d: measure(
            np.load(HOME_DIR / "backend_check" / (d + ".npy"), allow_pickle=False),
            first,
        )
        for d in ("cpu", "cuda")
    }
    require(
        all(accepted(r) for r in vs.values()), "Terminal first-eight parity mismatch"
    )
    invocation_ids = [p.stem for p in sorted((HOME_DIR / "invocations").glob("*.json"))]
    obs = [
        o
        for i in invocation_ids
        for o in cache.json_file(HOME_DIR / "invocations" / (i + ".json"))[
            "gpu_samples"
        ]
    ] + observations
    require(
        obs
        and {o["gpu_uuid"] for o in obs}
        == {o["gpu_uuid"] for o in preflight["gpu0_backend_observations"]["cuda"]},
        "Unverified production CUDA process",
    )
    peak = int((group() / "memory.peak").read_text())
    rc = dict(
        plan_sha256=PLAN,
        bindings_sha256=H(HOME_DIR / "binding.json"),
        complete_sha256=terminal,
        model_sha256=cache.pilot.WEIGHT_SHA,
        server_sha256=SERVER,
        builder_sha256=BUILDER,
        verification_code_sha256=H(Path(__file__)),
        row_map_sha256=plan["files"]["rows.jsonl.gz"],
        keys_sha256=plan["files"]["keys.txt"],
        input_source_sha256={k: cache.corpus.HASHES[k] for k in ("tatoeba", "kaikki")},
        licensed_rows=len(rows),
        rows_by_source=plan["domains"],
        indexed_vectors=n,
        mapping_min=min(usage),
        mapping_max=max(usage),
        max_links_per_vector=max(usage.values()),
        dimension=1024,
        shards=len(shard_hashes),
        payload_bytes=n * 1024 * 4,
        vector_ordered_payload_sha256=vhash.hexdigest(),
        shard_arrays_sha256=shard_hashes,
        norms=dict(
            min=float(min(norms)),
            max=float(max(norms)),
            mean=float(np.mean(norms)),
            max_absolute_error=float(max(abs(v - 1) for v in norms)),
        ),
        first_eight=preflight,
        terminal_first_eight_vs_backend=vs,
        terminal_first_eight_sha256=[
            sha256(row.tobytes()).hexdigest() for row in first
        ],
        observed_gpu_backend_pids=sorted({o["pid"] for o in obs}),
        gpu_uuid=obs[0]["gpu_uuid"],
        observed_gpu_peak_mib=max(o["memory_mib"] for o in obs),
        elapsed_last_invocation_seconds=monotonic() - t_start,
        affinity=sorted(os.sched_getaffinity(0)),
        cgroup_memory_max=int((group() / "memory.max").read_text()),
        cgroup_memory_peak=peak,
        cgroup_swap_peak=int((group() / "memory.swap.peak").read_text()),
        fallback=False,
        prior_invocations=invocation_ids,
        shard_receipt_count=len(seals["shard_receipts"]),
    )
    dump(HOME_DIR / "verification.json", rc)
    print("Validated", terminal, H(HOME_DIR / "verification.json"), flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    require(
        H(cache.Path(cache.__file__)) == BUILDER
        and H(cache.pilot.DEFAULT_SERVER) == SERVER
        and H(HOME_DIR / "plan/manifest.json") == PLAN,
        "Encoder or plan binding differs",
    )
    require(
        len(os.sched_getaffinity(0)) <= 2
        and (group() / "memory.max").read_text().strip().isdigit()
        and int((group() / "memory.max").read_text()) <= 6 * 2**30,
        "Missing CPU/memory bound",
    )

    def stop(signum, frame):
        raise SystemExit("Service stopped; complete shards preserved")

    signal.signal(signal.SIGTERM, stop)
    start = monotonic()
    stop_by = start + 880
    invocation = os.environ["INVOCATION_ID"]
    settings = cache.Settings("cuda", 2, 16, cache.pilot.DEFAULT_SERVER)
    observations = []
    errors = []
    finished = threading.Event()

    def watch():
        while not finished.wait(4):
            try:
                observations.extend(gpu_processes(settings.server))
            except (OSError, subprocess.SubprocessError, ValueError) as e:
                errors.append(str(e))

    with cache.lock(WORK), gpu_claim():
        pref = first_eight(stop_by)
        monitor = threading.Thread(target=watch, daemon=True)
        logs = HOME_DIR / "invocations"
        logs.mkdir(exist_ok=True)
        monitor.start()
        try:
            cache.encode(
                WORK, "translation", settings, PLAN, max(1, stop_by - monotonic())
            )
            finished.set()
            monitor.join()
            audit(pref, settings, start, observations)
        finally:
            finished.set()
            monitor.join()
            dump(
                logs / (invocation + ".json"),
                dict(
                    invocation=invocation,
                    unix=time(),
                    seconds=monotonic() - start,
                    gpu_samples=observations,
                    monitor_errors=errors,
                    complete_shards=len(
                        list((HOME_DIR / "shards").glob("*/receipt.json"))
                    ),
                ),
            )


if __name__ == "__main__":
    main()
