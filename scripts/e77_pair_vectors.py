"""E77 (references/pair_vectors_protocol.md): E76's learned field (256 numbers a side, read through each sign's gains)
with pairs of neighbouring signs adding learned vectors of their own (a hashed table of 2^18). One arm reading the first
2^26 tokens of MiniMind's token stream (data/e65/tokens.raw) once; against E76's frozen tok_gain (and E75's tok_wide,
E69's tok_plain).

    tok_pairs   E76's tok_gain with field_pairs=18

    python3 -W ignore scripts/e77_pair_vectors.py tok_pairs   the arm (not run again once its bits are saved; resumes from data/e77/tok_pairs_state)
    python3 -W ignore scripts/e77_pair_vectors.py             assemble references/evidence/e77_pair_vectors/result.json
"""

from contextlib import contextmanager
import fcntl
import json
import os
import shutil
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402
import e72_field_of_meaning as e72  # noqa: E402
import e73_vectors_learned as e73  # noqa: E402
import e75_wider_vectors as e75  # noqa: E402
import e76_sign_gains as e76  # noqa: E402

M, E65, WORK, E69W, E75W, E76W = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/e77", ROOT / "data/e69", ROOT / "data/e75", ROOT / "data/e76"
EVID = ROOT / "references/evidence/e77_pair_vectors"
N, FROM, BITS, STEP = 1 << 26, 1 << 25, 22, 1 << 22
FIELD, DIM = dict(e76.FIELD, field_pairs=18), e76.DIM
ARMS = ("tok_pairs",)



@contextmanager
def checkpoint_lock():
    with (ROOT / "data/checkpoint.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def recover(state):
    """Restore a completed write or its predecessor after an interrupted exchange."""
    new, old = (state.with_name(state.name + suffix) for suffix in ("_new", "_old"))
    with checkpoint_lock():
        if not state.exists():
            complete = False
            if (new / "part.npy").is_file() and (new / "progress.json").is_file():
                try:
                    progress = json.loads((new / "progress.json").read_bytes())
                    complete = isinstance(progress, dict) and isinstance(progress.get("done"), int)
                except (ValueError, UnicodeDecodeError):
                    pass
            if complete:
                new.rename(state)
            elif old.is_dir():
                old.rename(state)
            sync_directory(state.parent)
        if state.is_dir() or not old.exists():
            for obsolete in (new, old):
                if obsolete.is_dir():
                    shutil.rmtree(obsolete)


def checkpoint(m, state, got, progress):
    """Persist model, scored positions and resume cursor together after each step."""
    new, old = (state.with_name(state.name + suffix) for suffix in ("_new", "_old"))
    with checkpoint_lock():
        if old.exists():
            raise RuntimeError("Recover the previous checkpoint exchange before saving")
        if new.is_dir():
            shutil.rmtree(new)
        m.save(new)
        np.save(new / "part.npy", got)
        for file in new.iterdir():
            with file.open("rb") as stream:
                os.fsync(stream.fileno())
        with (new / "progress.json").open("w") as stream:
            json.dump(progress, stream)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(new)
        sync_directory(state.parent)
        if state.exists():
            state.rename(old)
            sync_directory(state.parent)
        new.rename(state)
        sync_directory(state.parent)
        if old.is_dir():
            shutil.rmtree(old)


def run(arm):
    assert arm in ARMS
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / f"{arm}.npy"
    if out.exists():
        print(arm, "done already")
        return
    ids, first, n, line_end = e69.stream("tok")
    counts = np.bincount(first, minlength=n)
    S = e64.CHINESE
    table = mixer.views(**S["views"])
    extra = dict(FIELD, field_vectors=mixer.neighbour_vectors(first, n, dim=DIM))  # only the field's vectors are wider; the code of questions is built as before
    state, part = WORK / f"{arm}_state", WORK / f"{arm}_part.npy"
    recover(state)
    inside = state / "part.npy"  # since the third restart the bits so far are kept inside the saved state
    if (state / "progress.json").exists() and not (state / "saving").exists() and (inside.exists() or part.exists()):  # resume after a restart of the machine
        m = mixer.Mixer.load(state)
        prog = json.loads((state / "progress.json").read_text())
        done, cpu0 = prog["done"], prog["cpu_seconds"]
        got = np.load(inside if inside.exists() else part)
    else:
        m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, n)), table, content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=BITS), **extra)
        done, cpu0 = 0, 0.0
        got = np.zeros(N, np.float32)
    t0 = time.process_time()
    for a in range(done, N, STEP):
        got[a : a + STEP] = m.read(ids, a, a + STEP)
        print(json.dumps(dict(arm=arm, signs=a + STEP, last=round(float(got[a : a + STEP].mean()), 4), cpu_seconds=round(cpu0 + time.process_time() - t0))), flush=True)
        if a + STEP < N:  # a saved state after every step: the machine restarts without notice
            checkpoint(m, state, got, dict(done=a + STEP, cpu_seconds=cpu0 + time.process_time() - t0))
    cpu = cpu0 + time.process_time() - t0
    np.save(WORK / f"{arm}.tmp.npy", got)
    (WORK / f"{arm}.tmp.npy").rename(out)
    import shutil

    shutil.rmtree(state, ignore_errors=True)
    part.unlink(missing_ok=True)
    (WORK / f"{arm}.json").write_text(json.dumps(dict(cpu_seconds=cpu, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, cells=int(m.start[-1]), field_weights=int(m.fw.size + m.fgw.size))) + "\n")


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    src = dict(tok_pairs=WORK, tok_gain=E76W, tok_wide=E75W, tok_plain=E69W)
    bits = {a: np.load(d / f"{a}.npy").astype(np.float64)[FROM:] for a, d in src.items()}
    cost = {a: json.loads((d / f"{a}.json").read_text()) for a, d in src.items()}
    diff = lambda a, b, lo=0, hi=None: e64.interval(e64.blocks(bits[a][lo:hi] - bits[b][lo:hi]), e64.blocks(np.ones(len(bits[a][lo:hi]))))
    res = dict(protocol="references/pair_vectors_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, field=dict(FIELD), vector_numbers_a_side=DIM, controls="E76's tok_gain, E75's tok_wide and E69's tok_plain, as frozen",
               arms={a: dict(bits_per_token=float(bits[a].mean()), **cost[a]) for a in bits},
               differences=dict(pairs_minus_gain=diff("tok_pairs", "tok_gain"), pairs_minus_wide=diff("tok_pairs", "tok_wide"), pairs_minus_plain=diff("tok_pairs", "tok_plain"),
                                pairs_minus_gain_third_quarter=diff("tok_pairs", "tok_gain", 0, 1 << 24), pairs_minus_gain_last_quarter=diff("tok_pairs", "tok_gain", 1 << 24, None)),
               by_block_of_2_22=[float((bits["tok_pairs"][i : i + STEP] - bits["tok_gain"][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)])
    D, A = res["differences"], res["arms"]
    res["predictions"] = dict(pairs_help=bool(D["pairs_minus_gain"]["mean"] <= -0.04 and D["pairs_minus_gain"]["hi"] < 0),
                              the_gain_does_not_fade=bool(-D["pairs_minus_gain_last_quarter"]["mean"] >= 0.8 * -D["pairs_minus_gain_third_quarter"]["mean"]),
                              cost=bool(A["tok_pairs"]["cpu_seconds"] <= 1.2 * A["tok_gain"]["cpu_seconds"] and A["tok_pairs"]["peak_gb"] <= A["tok_gain"]["peak_gb"] + 1.5))
    p = res["predictions"]
    res["decisions"] = dict(pairs_in_the_next_learner_at_scale=bool(p["pairs_help"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(differences=D, predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
