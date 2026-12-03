"""Run the registered E66b first-sight memory with a durable bit trace and rolling mixer state."""

from hashlib import sha256
import os
import signal
import time
from zipfile import ZipFile

import numpy as np

from ilm.mixer import Mixer
from scripts.e66b_workstation_audit import TOK, WORK, check, digest, read
from scripts.e79_learner_over_like_text import (
    atomic_json,
    frozen_read,
    save_state,
    state_progress,
    sync_dir,
)
from scripts.gpu.train_beside_like_text import build_mixer


def probability(bits):
    return (2.0 ** (-np.asarray(bits, np.float64))).astype(np.float32)


def save_probabilities(path, trace, held):
    with ZipFile(path, "w", allowZip64=True) as archive:
        with archive.open("train.npy", "w", force_zip64=True) as stream:
            np.lib.format.write_array_header_1_0(
                stream, dict(descr="<f4", fortran_order=False, shape=trace.shape)
            )
            for start in range(0, len(trace), 1 << 20):
                stream.write(probability(trace[start : start + (1 << 20)]).tobytes())
        for key, bits in held.items():
            with archive.open(key + ".npy", "w") as stream:
                np.save(stream, probability(bits), allow_pickle=False)
    with path.open("rb") as f:
        os.fsync(f.fileno())


def compare_prefix(reference, candidate):
    """Compare the actual float32 NPY payloads without loading another training trace."""
    with ZipFile(reference) as a, ZipFile(candidate) as b, a.open(
        "train.npy"
    ) as x, b.open("train.npy") as y:
        shapes = []
        for stream in (x, y):
            check(np.lib.format.read_magic(stream) == (1, 0), "Unexpected NPY version")
            shape, column, dtype = np.lib.format.read_array_header_1_0(stream)
            check(
                not column and len(shape) == 1 and dtype == np.float32,
                "Unexpected trace layout",
            )
            shapes.append(shape[0])
        check(shapes[0] <= shapes[1], "Candidate trace is too short")
        for block in iter(lambda: x.read(4 << 20), b""):
            check(y.read(len(block)) == block, "A/B first-sight probabilities differ")
        return shapes[0]


def run(
    data,
    work,
    binding,
    tok,
    vocab,
    bits,
    stop,
    *,
    chunk=1 << 18,
    interval=1 << 24,
    reference=None,
    expected_state_bytes=None,
):
    work.mkdir(parents=True, exist_ok=True)
    manifest = read(data / "manifest.json")
    train, dev, test = [
        np.load(data / (part + "_tokens.npy"), mmap_mode="r")
        for part in ("train", "dev", "test")
    ]
    n, d = len(train), len(dev)
    check(d == len(test), "Unequal held intervals")
    ids = np.empty(n + 2 * d, np.int64)
    ids[:n], ids[n : n + d], ids[n + d :] = train, dev, test
    state, tracefile = work / "roll", work / "train_bits.f32"
    if not state.exists() and state.with_suffix(".old").exists():
        state.with_suffix(".old").rename(state)
    hasher = sha256()
    start_time = time.monotonic()
    if state.exists():
        pos = read(state / "progress.json")["tokens"]
        record = state_progress(state, pos, binding)
        check(
            0 < pos <= n and tracefile.stat().st_size == n * 4, "Invalid resume cursor"
        )
        trace = np.memmap(tracefile, shape=(n,), mode="r+", dtype=np.float32)
        hasher.update(trace[:pos])
        check(
            hasher.hexdigest() == record["prefix_sha256"],
            "Training trace prefix changed",
        )
        model = Mixer.load(state, mmap="c")
        seconds = record["compute_seconds"]
        print(f"Restored {pos:,} authenticated first-sight probabilities", flush=True)
    else:
        trace = np.memmap(tracefile, shape=(n,), mode="w+", dtype=np.float32)
        pos = 0
        model = build_mixer(ids[:n], vocab, tok, bits)
        seconds = time.monotonic() - start_time
    actual_bytes = sum(getattr(model, k).nbytes for k in model.STATE)
    if expected_state_bytes is not None:
        check(
            actual_bytes == expected_state_bytes,
            "Production mixer size differs from admission",
        )
    print(
        f"Memory fit at {pos:,}/{n:,}, {actual_bytes:,} bytes of mixer state",
        flush=True,
    )
    while pos < n:
        end = min(pos + chunk, n)
        start_time = time.monotonic()
        trace[pos:end] = model.read(ids, pos, end)
        seconds += time.monotonic() - start_time
        hasher.update(trace[pos:end])
        pos = end
        paused = stop(pos)
        if pos == chunk or pos % interval == 0 or pos == n or paused:
            trace.flush()
            save_state(
                model,
                state,
                lambda: dict(
                    tokens=pos,
                    binding=binding,
                    prefix_sha256=hasher.hexdigest(),
                    compute_seconds=seconds,
                ),
            )
            print(
                f"Durable memory checkpoint {pos:,}/{n:,}, {seconds:.1f} compute seconds",
                flush=True,
            )
            if paused:
                return 75
    frozen_dev = frozen_read(model, ids, n, dev)
    check(
        np.array_equal(frozen_dev, frozen_read(model, ids, n, dev)),
        "Frozen development replay differs",
    )
    frozen_test = frozen_read(model, ids, n, test)
    learning = model.read(ids, n, n + 2 * d)
    held = dict(
        dev_frozen=frozen_dev,
        test_frozen=frozen_test,
        dev_learning=learning[:d],
        test_learning=learning[d:],
    )
    staged = data / "memory.next.npz"
    save_probabilities(staged, trace, held)
    prefix = compare_prefix(reference, staged) if reference else None
    if reference:
        check(prefix == 50_000_000, "Incomplete A prefix comparison")
    per = {
        k: float(
            v.astype(np.float64)[1:].mean()
            * d
            / manifest[k.split("_")[0] + "_characters"]
        )
        for k, v in held.items()
    }
    seal = dict(
        binding=binding,
        train_tokens=n,
        trace_sha256=hasher.hexdigest(),
        npz_sha256=digest(staged),
        identical_A_prefix_tokens=prefix,
    )
    staged.replace(data / "memory.npz")
    sync_dir(data)
    atomic_json(work / "completion.json", seal)
    atomic_json(
        data / "memory.json",
        dict(
            seconds=round(seconds, 1),
            mixer_bits=bits,
            frozen_read_repeats=True,
            training_bits_per_token_last_stretch=float(
                trace[-min(n, 1 << 22) :].mean()
            ),
            bits_per_character=per,
        ),
    )
    return 0


def main():
    from transformers import AutoTokenizer

    work = WORK / "setting_B"
    paused = False

    def request_pause(*_):
        nonlocal paused
        paused = True

    signal.signal(signal.SIGTERM, request_pause)
    tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    binding = read(work / "binding.json")
    check(
        len(tok) == 6400 and tok("\n", add_special_tokens=False)["input_ids"] == [201],
        "Unexpected tokenizer",
    )
    return run(
        WORK / "B",
        work / "memory",
        digest(work / "binding.json"),
        tok,
        len(tok),
        24,
        lambda _: paused,
        reference=WORK / "A/memory.npz",
        expected_state_bytes=binding["state_bytes"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
