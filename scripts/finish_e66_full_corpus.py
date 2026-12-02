"""Finish the two frozen E66 full-stream arms. Default invocation is local only."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np

if __package__:
    from .collect_e66_training import collect
    from .replay_e66_frozen_join import hash_file, infer, joined
else:
    from collect_e66_training import collect
    from replay_e66_frozen_join import hash_file, infer, joined

REPO = Path(__file__).resolve().parents[1]
DEFAULT = REPO / "artifacts/e66_full_corpus"
BASE = REPO / "artifacts/e66_workstation"
PROTOCOL = REPO / "references/e66_full_corpus_workstation_protocol.md"
PROTOCOL_SHA = "83e23d477e2a2397a19b8b5943213c2b2e5bf7201a4572bd8d0619addfab267f"
AUDIT = REPO / "references/evidence/e66_character_units.json"
AUDIT_SHA = "81c227f19d37ae02dfd0e5dbb33bb28e6fea97a6cd92f1ff46c2881cc677492f"
TRAIN_SHA = "390177ef5e06f03b6d7ded00e0a3c76779314b66cbacb713db4e4c2d0a88c862"
ARMS = ("plain", "mixer")
PUBLIC = ("plain.jsonl", "mixer.jsonl", "workstation.json", "equal_memory.json")
PRIVATE = "endpoint_probabilities.npz"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def check(path, expected):
    require(hash_file(path) == expected, f"Digest mismatch: {path}")


def endpoints(root):
    for arm in ARMS:
        marker = root / arm / "complete"
        require(marker.is_file() and marker.stat().st_size, f"Waiting for {marker}")
    check(PROTOCOL, PROTOCOL_SHA)
    check(AUDIT, AUDIT_SHA)


def lock(stack, path, supplied, default_fd):
    """flock is tied to an open file description. Reuse a shell's matching FD."""
    fd = supplied if supplied is not None else default_fd
    try:
        inherited = os.path.samestat(os.fstat(fd), path.stat())
    except OSError:
        inherited = False
    if supplied is not None:
        require(inherited, f"FD {fd} does not identify {path}")
    if not inherited:
        fd = stack.enter_context(path.open("a")).fileno()
    # Never explicitly unlock an inherited FD. Its owner's lock must survive us.
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def input_facts(root):
    meta = read(root / "input.json")
    old = read(BASE / "input.json")
    audit = read(AUDIT)
    for key in (
        "source_sha256",
        "prefix_sha256",
        "tokenizer_revision",
        "heldout_chars",
    ):
        require(meta[key] == old[key], f"Full stream differs from E66: {key}")
    require(
        meta["train_sha256"] == TRAIN_SHA and meta["heldout_sha256"] == audit["source"],
        "Wrong training or held text receipt",
    )
    require(
        meta["equal_prefix_tokens"] == old["train_tokens"] == 50_000_000
        and meta["train_tokens"] > meta["equal_prefix_tokens"],
        "Wrong full stream size",
    )
    require(
        math.isfinite(meta["preparation_seconds"]) and meta["preparation_seconds"] > 0,
        "Missing measured token preparation time",
    )
    check(root / "train.txt", TRAIN_SHA)
    check(root / "heldout.txt", audit["source"])
    check(root / "all_tokens.npy", meta["all_tokens_sha256"])
    check(BASE / "prefix.npy", meta["prefix_sha256"])
    require(
        (root / "tok").samefile(BASE / "tok")
        and (root / "tok").resolve().name == audit["tokenizer_revision"],
        "Wrong shared tokenizer",
    )
    tokens = np.load(root / "all_tokens.npy", mmap_mode="r", allow_pickle=False)
    prefix = np.load(BASE / "prefix.npy", mmap_mode="r", allow_pickle=False)
    require(
        tokens.dtype == prefix.dtype == np.int32
        and tokens.shape == (meta["train_tokens"],)
        and prefix.shape == (meta["equal_prefix_tokens"],),
        "Wrong token array",
    )
    for i in range(0, len(prefix), 1_000_000):
        require(
            np.array_equal(prefix[i : i + 1_000_000], tokens[i : i + 1_000_000]),
            "Prefix mismatch",
        )
    for arm in ARMS:
        require(
            (root / arm / "train_tokens.npy").samefile(root / "all_tokens.npy"),
            f"Wrong {arm} input",
        )
    # Only these public input fields leave the private training directory.
    keys = (
        "source_sha256",
        "train_sha256",
        "heldout_sha256",
        "prefix_sha256",
        "tokenizer_revision",
        "train_tokens",
        "train_chars",
        "heldout_chars",
        "equal_prefix_tokens",
        "all_tokens_sha256",
        "preparation_seconds",
    )
    return {k: meta[k] for k in keys}


def curves(root, stage):
    collect(root, stage)
    report = read(stage / "workstation.json")
    rows = {}
    for arm in ARMS:
        curve = [
            json.loads(s)
            for s in (stage / f"{arm}.jsonl").read_bytes().splitlines()
            if s.strip()
        ]
        metrics = {"network", "network_second_half"}
        if arm == "mixer":
            metrics.update(("memory", "share", "joined"))
        for r in curve:
            require(
                set(r)
                == {
                    "mode",
                    "step",
                    "trained_seconds",
                    "memory_seconds",
                    "tokens_seen",
                    "bits_per_character",
                }
                and set(r["bits_per_character"]) == metrics,
                f"Unexpected public {arm} curve fields",
            )
            require(
                all(
                    type(r[k]) in (float, int) and math.isfinite(r[k]) and r[k] >= 0
                    for k in (
                        "trained_seconds",
                        "memory_seconds",
                        "tokens_seen",
                        "step",
                    )
                ),
                f"Invalid {arm} checkpoint",
            )
        require(
            curve[0]["step"] == 0 and curve[0]["trained_seconds"] == 0,
            "Missing initial measurement",
        )
        # A restart after an endpoint write may repeat a checkpoint. Preserve all rows.
        times = {}
        for r in curve:
            key = r["step"], r["trained_seconds"]
            if key in times:
                require(
                    times[key] == r["bits_per_character"],
                    "Conflicting duplicate checkpoint",
                )
            times[key] = r["bits_per_character"]
        checkpoints = list(times)
        require(
            all(
                a[0] < b[0] and a[1] < b[1]
                for a, b in zip(checkpoints, checkpoints[1:])
            ),
            f"Reversed {arm} curve",
        )
        require(
            len(checkpoints) == 25
            and all(abs(t - i * 300) < 150 for i, (_, t) in enumerate(checkpoints)),
            f"Incomplete five-minute {arm} curve",
        )
        require(
            (curve[-1]["step"], curve[-1]["trained_seconds"]) == checkpoints[-1],
            "Wrong endpoint row",
        )
        rows[arm] = curve
    return rows, report


def memory_cost(log, rows):
    # The trainer measures cache reload time on restart. Recover the invocation
    # that actually streamed all the tokens, including when the last one only loaded.
    building = False
    for line in log.splitlines():
        if re.search(r"mixer: [\d,]+ of [\d,]+ tokens read", line):
            building = True
        m = re.search(r"memory written and all tokens scored in (\d+) s", line)
        if building and m:
            rounded = int(m[1])
            for row in rows:
                if abs(row["memory_seconds"] - rounded) <= 0.51:
                    return row["memory_seconds"], "build invocation, curve (0.1 s)"
            return rounded, "build invocation, trainer log (1 s)"
    raise ValueError("Missing full memory-build timing in owner.log")


def costs(root, rows, report):
    log = (root / "owner.log").read_text(errors="replace")
    starts = [
        datetime.fromisoformat(s.strip())
        for s in log.splitlines()
        if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", s.strip())
    ]
    require(starts, "Missing persistent runner start in owner.log")
    first = min(starts)
    previous = first
    for arm in ARMS:
        entry = report["runs"][arm]
        start = datetime.fromisoformat(
            (root / arm / "wall-start.txt").read_text().strip()
        )
        end = datetime.fromisoformat(entry["end"])
        require(
            previous <= start <= datetime.fromisoformat(entry["start_latest"]) <= end,
            "Invalid serial wall times",
        )
        entry.update(
            first_start=start.isoformat(),
            wall_seconds_including_interruptions=(end - start).total_seconds(),
        )
        previous = end
    seconds, resolution = memory_cost(log, rows["mixer"])
    return dict(
        runner_start=first.isoformat(),
        through_training_end_seconds=(previous - first).total_seconds(),
        token_preparation_seconds=report["inputs"]["preparation_seconds"],
        online_memory_build_seconds=seconds,
        memory_timing_source=resolution,
    )


def replay_scores(arrays, rows, audit):
    memory = arrays["memory"]
    split = 32767
    for key in ("memory", *ARMS):
        p = arrays[key]
        require(
            p.shape == (65535,) and np.isfinite(p).all() and ((p > 0) & (p <= 1)).all(),
            f"Invalid held probabilities: {key}",
        )
    ratio = audit["all_chars_per_token"]
    span = audit["spans"]["paired"]
    chars = span["character_count"][0]
    require(
        span["character_count"] == [95443, 95443]
        and span["exact_decode"]
        and (span["start_token"], span["end_token_exclusive"]) == (32768, 65536),
        "Wrong paired interval",
    )
    scale = ratio * 32768 / chars

    def loss(p):
        return float(-np.log2(p).mean() / ratio)

    arms, drifts = {}, {}
    for arm in ARMS:
        p = arrays[arm]
        share, j = joined(p, memory)
        arrays[arm + "_joined"] = j
        network, mixed = loss(p[split:]), loss(j)
        log = rows[arm][-1]["bits_per_character"]
        drifts[arm + "_network"] = abs(network - log["network_second_half"])
        drifts[arm + "_full_network"] = abs(loss(p) - log["network"])
        if arm == "mixer":
            drifts["mixer_joined"] = abs(mixed - log["joined"])
            drifts["memory_alone"] = abs(loss(memory[split:]) - log["memory"])
        arms[arm] = dict(
            network=network,
            joined=mixed,
            share=share,
            network_literal_bpc=network * scale,
            joined_literal_bpc=mixed * scale,
            step=rows[arm][-1]["step"],
            training_seconds=rows[arm][-1]["trained_seconds"],
        )
    gains = (np.log2(arrays["mixer_joined"]) - np.log2(arrays["plain_joined"])) / ratio
    gain = float(gains.mean())
    require(
        abs(gain - (arms["plain"]["joined"] - arms["mixer"]["joined"])) < 1e-10,
        "Inconsistent sign or denominator",
    )
    valid = max(drifts.values()) <= 0.0001
    if not valid:
        decision = "withhold_endpoint_interpretation"
    elif gain < 0.02:
        decision = "retain_plain_training_plus_memory"
    elif gain > 0.02:
        decision = "require_second_seed_before_adoption"
    else:
        decision = "exactly_on_registered_margin"
    return dict(
        arms=arms,
        paired_targets=32768,
        calibration_targets=split,
        chars=chars,
        registered_chars_per_token=ratio,
        literal_paired_factor=scale,
        memory_alone_bpc=loss(memory[split:]),
        gain_joint_training_bpc=gain,
        gain_joint_training_literal_bpc=gain * scale,
        block_gains_bpc=[float(x.mean()) for x in np.array_split(gains, 16)],
        block_targets=2048,
        positive_means="lower joined loss from joint training",
        margin=0.02,
        in_zero_to_002_region=0 <= gain <= 0.02,
        endpoint_drifts=drifts,
        max_endpoint_drift=max(drifts.values()),
        replay_valid=valid,
        decision=decision,
    )


def replay(root, rows, meta):
    import torch
    from transformers import AutoTokenizer, LlamaConfig

    torch.set_num_threads(2)
    hw = torch.cuda.get_device_name(0)
    require(hw == "NVIDIA GeForce RTX 4090 D", "Expected workstation 4090 D")
    tok = AutoTokenizer.from_pretrained(root / "tok", local_files_only=True)
    audit = read(AUDIT)
    ids = np.asarray(
        tok(
            (root / "heldout.txt").read_text(encoding="utf-8"),
            add_special_tokens=False,
            verbose=False,
        )["input_ids"],
        dtype=np.int64,
    )
    require(
        len(ids) == audit["all_tokens"] and len(tok) == 6400, "Held encoding changed"
    )
    cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=512,
        intermediate_size=1408,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        bos_token_id=tok.bos_token_id or 1,
        eos_token_id=tok.eos_token_id or 2,
    )
    path = root / "mixer/memory_probabilities.npz"
    with ZipFile(path) as z, z.open("train.npy") as f:
        version = np.lib.format.read_magic(f)
        require(version == (1, 0), "Unexpected NumPy memory-cache header")
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        require(
            shape == (meta["train_tokens"],) and dtype == np.float32,
            "Wrong full-corpus memory cache",
        )
    with np.load(path, allow_pickle=False) as z:
        arrays = {"memory": z["held"][1:].astype(np.float64)}
    for arm in ARMS:
        arrays[arm] = infer(
            root / arm / "checkpoint.pt", rows[arm][-1], cfg, ids[:65536]
        )
    result = replay_scores(arrays, rows, audit)
    result.update(
        hardware=hw,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        memory=hash_file(path),
    )
    for arm in ARMS:
        result["arms"][arm]["checkpoint"] = hash_file(root / arm / "checkpoint.pt")
    return arrays, result


def verify(root, dest=None):
    endpoints(root)
    if dest is None:
        dest = root / "verified"
    manifest = read(dest / "manifest.json")
    require(
        manifest["protocol_sha256"] == PROTOCOL_SHA
        and set(manifest["files"]) == set((*PUBLIC, PRIVATE)),
        "Wrong sealed bundle",
    )
    for name, digest in manifest["files"].items():
        check(dest / name, digest)
    originals = [
        "input.json",
        *(
            f"{arm}/{item}"
            for arm in ARMS
            for item in ("complete", "wall-start.txt", "wall-start-latest.txt")
        ),
    ]
    require(set(manifest["inputs"]) == set(originals), "Incomplete source bindings")
    for name, digest in manifest["inputs"].items():
        check(root / name, digest)
    result = read(dest / "equal_memory.json")
    require(
        result["probabilities"] == manifest["files"][PRIVATE],
        "Wrong probability receipt",
    )
    require(
        result["protocol_sha256"] == PROTOCOL_SHA
        and result["replay_valid"] is True
        and result["max_endpoint_drift"] <= 0.0001,
        "Endpoint replay was not validated",
    )
    rows = {}
    report = read(dest / "workstation.json")
    require(
        report["protocol_sha256"] == PROTOCOL_SHA
        and result["input_sha256"] == manifest["inputs"]["input.json"],
        "Wrong receipt binding",
    )
    for arm in ARMS:
        check(root / arm / "log.jsonl", manifest["files"][arm + ".jsonl"])
        check(root / arm / "checkpoint.pt", result["arms"][arm]["checkpoint"])
        rows[arm] = [
            json.loads(s)
            for s in (dest / (arm + ".jsonl")).read_bytes().splitlines()
            if s.strip()
        ]
        run = report["runs"][arm]
        require(
            run["final"] == rows[arm][-1]
            and run["evaluations"] == len(rows[arm])
            and run["log_sha256"] == manifest["files"][arm + ".jsonl"],
            "Collector receipt mismatch",
        )
    check(root / "mixer/memory_probabilities.npz", result["memory"])
    with np.load(dest / PRIVATE, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in ("memory", *ARMS)}
        with np.load(
            root / "mixer/memory_probabilities.npz", allow_pickle=False
        ) as cache:
            require(
                np.array_equal(cache["held"][1:], arrays["memory"]),
                "Wrong common memory array",
            )
        recount = replay_scores(arrays, rows, read(AUDIT))
        for arm in ARMS:
            require(
                np.array_equal(arrays[arm + "_joined"], saved[arm + "_joined"]),
                "Joined array mismatch",
            )
            require(
                all(
                    result["arms"][arm][k] == v for k, v in recount["arms"][arm].items()
                ),
                "Arm replay recount differs",
            )
        require(
            all(result[k] == v for k, v in recount.items() if k != "arms"),
            "Replay recount differs",
        )
    return dest


def finish(args):
    root = args.root.resolve()
    endpoints(root)
    if args.verify_only or (root / "verified").exists():
        return verify(root)
    with ExitStack() as locks:
        lock(locks, root / "owner.lock", args.owner_lock_fd, 7)
        lock(locks, REPO / "artifacts/ilm_gpu0.lock", args.gpu_lock_fd, 8)
        lock(locks, BASE / "owner.lock", args.previous_owner_lock_fd, 9)
        if (root / "verified").exists():
            return verify(root)
        start = time.monotonic()
        meta = input_facts(root)
        with TemporaryDirectory(dir=root, prefix=".finish-") as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir(mode=0o700)
            rows, report = curves(root, stage)
            report["inputs"] = meta
            timing = costs(root, rows, report)
            arrays, result = replay(root, rows, meta)
            np.savez_compressed(stage / PRIVATE, **arrays)
            result.update(
                protocol=PROTOCOL.name,
                protocol_sha256=PROTOCOL_SHA,
                character_audit_sha256=AUDIT_SHA,
                input_sha256=hash_file(root / "input.json"),
                probabilities=hash_file(stage / PRIVATE),
                scope=report["scope"],
            )
            end = datetime.now(timezone.utc)
            timing.update(
                replay_and_verification_seconds=time.monotonic() - start,
                replay_finished=end.isoformat(),
                runner_start_through_replay_seconds=(
                    end - datetime.fromisoformat(timing["runner_start"])
                ).total_seconds(),
            )
            report.update(
                protocol=PROTOCOL.name, protocol_sha256=PROTOCOL_SHA, costs=timing
            )
            write(stage / "workstation.json", report)
            write(stage / "equal_memory.json", result)
            if not result["replay_valid"]:
                failed = root / f"failed-replay-{time.time_ns()}"
                stage.rename(failed)
                raise ValueError(
                    f"Replay drift exceeded 0.0001 BPC. Private diagnostics: {failed}"
                )
            originals = [
                "input.json",
                *(
                    f"{arm}/{item}"
                    for arm in ARMS
                    for item in ("complete", "wall-start.txt", "wall-start-latest.txt")
                ),
            ]
            write(
                stage / "manifest.json",
                dict(
                    protocol_sha256=PROTOCOL_SHA,
                    files={n: hash_file(stage / n) for n in (*PUBLIC, PRIVATE)},
                    inputs={n: hash_file(root / n) for n in originals},
                ),
            )
            verify(root, stage)
            stage.rename(root / "verified")
        return root / "verified"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="check sealed endpoint and delivery hashes on CPU",
    )
    for name in ("owner", "gpu", "previous-owner"):
        p.add_argument(
            "--" + name + "-lock-fd",
            type=int,
            help="inherited flock FD, otherwise autodetected",
        )
    args = p.parse_args()
    try:
        print(finish(args))
    except (FileNotFoundError, ValueError, BlockingIOError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
