"""Bounded E79 admission and crash recovery on generated tokens only."""

import hashlib
import json
import signal
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import e79_learner_over_like_text as core


def synthetic(folder, train=32):
    folder.mkdir()
    man = dict(setting="synthetic", smoke_test=True, sha256={})
    for k, n, shift in (("train", train, 0), ("dev", 12, 3), ("test", 12, 5)):
        x = (np.arange(n, dtype=np.int32) + shift) % 8
        np.save(folder / f"{k}_tokens.npy", x)
        man[f"{k}_tokens"] = man[f"{k}_characters"] = n
        man["sha256"][f"{k}_tokens"] = hashlib.sha256(x).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(man))


@pytest.fixture
def args(tmp_path):
    data = tmp_path / "data"
    synthetic(data)
    return SimpleNamespace(data=data, out=tmp_path / "run", bits=5, recipe="e78r", signs=8,
                           dim=2, pairs_bits=2, line_end=1, first_doubling=4, step=8,
                           save_every=16, keep_states="all", max_gb=3, also="")


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_changed_array_rejected(args, split):
    values = np.load(args.data / f"{split}_tokens.npy", mmap_mode="r+")
    values[-1] ^= 1
    values.flush()
    with pytest.raises(ValueError, match="SHA-256"):
        core.admit(args)


def test_also_authenticated(args):
    args.also = args.data.parent / "A"
    synthetic(args.also, train=16)
    np.load(args.also / "test_tokens.npy", mmap_mode="r+")[-1] ^= 1
    with pytest.raises(ValueError, match="SHA-256"):
        core.admit(args)


def test_out_of_range_despite_consistent_hash(args):
    p = args.data / "train_tokens.npy"
    x = np.load(p, mmap_mode="r+")
    x[-1] = -1
    x.flush()
    manifest = args.data / "manifest.json"
    m = json.loads(manifest.read_bytes())
    m["sha256"]["train_tokens"] = hashlib.sha256(x).hexdigest()
    manifest.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="vocabulary"):
        core.admit(args)


def test_admission_before_construction(args):
    args.bits = 25
    args.max_gb = 2
    with patch.object(core, "build", side_effect=AssertionError("constructed a learner")):
        with pytest.raises(SystemExit, match="planned peak"):
            core.run(args)
        args.max_gb = 24
        adm, _ = core.admit(args)
    assert adm["largest_arrays"]["cell"] == 10.5 * 2**30
    assert adm["resource_plan_bytes"] > adm["admitted_bytes"]


@pytest.mark.parametrize("recipe", ["e76", "e77", "e78r", "e76sr"])
def test_calculated_matches_live_arrays(args, recipe):
    args.recipe = recipe
    adm, (_, train, *_) = core.admit(args)
    m, _ = core.build(train, args.signs, args.line_end, args.bits, recipe, args.dim, args.pairs_bits)
    assert adm["state_bytes"] == core.state_bytes(m)
    assert adm["admitted_bytes"] == (core.state_bytes(m) + adm["stream_bytes"]
                                     + sum(getattr(m, k).nbytes for k in core.KEPT) + (1 << 29))


def read(p):
    return json.loads(p.read_bytes())


def test_interrupt_repair_and_replay(args, tmp_path):
    # Use the real Mixer, file format, and scoring paths. Keep only two tiny training intervals.
    args.also = tmp_path / "A"
    synthetic(args.also, train=16)
    control = tmp_path / "control"
    out = args.out
    args.out = control
    core.run(args)
    args.out = out
    original_save = core.save_state

    def interrupt(m, folder, progress):
        original_save(m, folder, progress)
        raise InterruptedError("after durable checkpoint")

    with patch.object(core, "save_state", interrupt), pytest.raises(InterruptedError):
        core.run(args)
    assert (out / "states/at_16/progress.json").is_file()
    # This mirrors a kill between the checkpoint and publication of its point receipt.
    (out / "measurements.jsonl").write_bytes(b'{"tokens":')
    with patch.object(core, "build", side_effect=AssertionError("cold build on resume")):
        core.run(args)
    for t in (16, 32):
        assert read(out / f"states/at_{t}/progress.json")["digest"] == read(control / f"states/at_{t}/progress.json")["digest"]
        with np.load(out / f"evals/at_{t}.npz") as x, np.load(control / f"evals/at_{t}.npz") as y:
            assert x.files == y.files
            for k in x.files:
                np.testing.assert_array_equal(x[k], y[k])
        core.replay(SimpleNamespace(out=out, at=t, data=args.data))
    first = read(out / "invocations/000001.json")
    second = read(out / "invocations/000002.json")
    assert first["preprocessing"]["training_prefix_positions"] == 32 and first["cpu_seconds"]["preprocessing"] > 0
    assert first["cpu_seconds"]["saving"] > 0
    assert second["preprocessing"]["training_prefix_positions"] == 0 and second["cpu_seconds"]["preprocessing"] == 0
    assert read(out / "finished.json")["interrupted_invocations"] == [1]
    baseline = (control / "train_bits.f32").read_bytes()
    assert (out / "train_bits.f32").read_bytes() == baseline

    # Damage earlier evidence even though a later state and completion marker exist.
    (out / "evals/at_16.npz").write_bytes(b"torn")
    (out / "finished.json").write_bytes(b"{")
    with patch.object(core, "build", side_effect=AssertionError("duplicated state")):
        core.run(args)
    assert read(out / "invocations/000003.json")["restart_token"] == 16
    assert [json.loads(line)["tokens"] for line in (out / "measurements.jsonl").read_text().splitlines()] == [16, 32]
    np.testing.assert_equal(np.load(out / "evals/at_16.npz")["test_frozen"], np.load(control / "evals/at_16.npz")["test_frozen"])

    # A corrupt static tree must trigger fallback before Mixer.load touches it.
    (out / "states/at_32/shape.npz").write_bytes(b"broken tree")
    with patch.object(core, "build", side_effect=AssertionError("rebuilt from zero")):
        core.run(args)
    assert read(out / "invocations/000004.json")["restart_token"] == 16
    assert read(out / "states/at_32/progress.json")["digest"] == read(control / "states/at_32/progress.json")["digest"]

    # Corruption of a previously committed training loss forces regeneration of that prefix.
    with (out / "train_bits.f32").open("r+b") as f:
        f.write(b"bits")
    core.run(args)
    assert read(out / "invocations/000005.json")["restart_token"] == 0
    assert (out / "train_bits.f32").read_bytes() == baseline
    a_data = args.also
    args.also = ""
    with pytest.raises(SystemExit, match="input binding"):
        core.run(args)
    args.also = a_data
    args.keep_states = "last"
    with pytest.raises(SystemExit, match="input binding"):
        core.run(args)


def test_cli_signal_resume_from_rolling_state(args):
    options = ["--data", str(args.data), "--bits", "5", "--recipe", "e78r", "--signs", "8",
               "--line-end", "1", "--dim", "2", "--pairs-bits", "2", "--first-doubling", "4",
               "--step", "8", "--save-every", "8", "--max-gb", "3"]
    runner = [sys.executable, core.__file__]
    admission = json.loads(subprocess.check_output([*runner, "admit", *options]))
    assert admission["states_to_keep"] == 2
    cli_args = ["run", *options, "--out", str(args.out)]
    inject = """from scripts import e79_learner_over_like_text as c
import os, signal
save = c.save_state
def cut(m, folder, progress):
    save(m, folder, progress)
    if folder.name == 'roll_8':
        os.kill(os.getpid(), signal.SIGTERM)
c.save_state = cut
c.main()
"""
    killed = subprocess.run([sys.executable, "-c", inject, *cli_args], cwd=core.ROOT, timeout=90)
    assert killed.returncode == -signal.SIGTERM
    subprocess.run([*runner, *cli_args], check=True, timeout=90)
    second = read(args.out / "invocations/000002.json")
    assert second["restart_token"] == 8
    assert second["resources"]["address_space_limit_bytes"] == 3 * 2**30
    assert second["resources"]["resource_plan_bytes"] == admission["resource_plan_bytes"]
    assert not list((args.out / "states").glob("roll_*"))
    result = json.loads(subprocess.check_output([*runner, "replay", "--out", str(args.out),
                                                "--data", str(args.data), "--at", "32"]))
    assert result["the_same_bits"]
