"""E75 (references/wider_vectors_protocol.md): E73's learned field with vectors of 128 numbers a side instead of 64.
One arm reading the first 2^26 tokens of MiniMind's token stream (data/e65/tokens.raw) once; against E73's frozen tok_learn
(and E72's tok_field, E69's tok_plain).

    tok_wide   E73's tok_learn with neighbour_vectors(..., dim=128)

    python3 -W ignore scripts/e75_wider_vectors.py tok_wide   the arm (not run again once its bits are saved; resumes from data/e75/tok_wide_state)
    python3 -W ignore scripts/e75_wider_vectors.py            assemble references/evidence/e75_wider_vectors/result.json
"""

import json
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

M, E65, WORK, E69W, E72W, E73W = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/e75", ROOT / "data/e69", ROOT / "data/e72", ROOT / "data/e73"
EVID = ROOT / "references/evidence/e75_wider_vectors"
N, FROM, BITS, STEP = 1 << 26, 1 << 25, 22, 1 << 22
FIELD, DIM = e73.FIELD, 128
ARMS = ("tok_wide",)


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
    if (state / "progress.json").exists() and not (state / "saving").exists() and part.exists():  # resume after a restart of the machine
        m = mixer.Mixer.load(state)
        prog = json.loads((state / "progress.json").read_text())
        done, cpu0 = prog["done"], prog["cpu_seconds"]
        got = np.load(part)
    else:
        m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, n)), table, content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=BITS), **extra)
        done, cpu0 = 0, 0.0
        got = np.zeros(N, np.float32)
    t0 = time.process_time()
    for a in range(done, N, STEP):
        got[a : a + STEP] = m.read(ids, a, a + STEP)
        print(json.dumps(dict(arm=arm, signs=a + STEP, last=round(float(got[a : a + STEP].mean()), 4), cpu_seconds=round(cpu0 + time.process_time() - t0))), flush=True)
        if (a + STEP) % (1 << 24) == 0 and a + STEP < N:  # a saved state every 2^24 tokens: the machine restarts without notice
            state.mkdir(parents=True, exist_ok=True)
            (state / "saving").write_text("")
            m.save(state)
            np.save(part, got)
            (state / "progress.json").write_text(json.dumps(dict(done=a + STEP, cpu_seconds=cpu0 + time.process_time() - t0)) + "\n")
            (state / "saving").unlink()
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
    bits = {"tok_wide": np.load(WORK / "tok_wide.npy").astype(np.float64)[FROM:], "tok_learn": np.load(E73W / "tok_learn.npy").astype(np.float64)[FROM:],
            "tok_field": np.load(E72W / "tok_field.npy").astype(np.float64)[FROM:], "tok_plain": np.load(E69W / "tok_plain.npy").astype(np.float64)[FROM:]}
    cost = {"tok_wide": json.loads((WORK / "tok_wide.json").read_text()), "tok_learn": json.loads((E73W / "tok_learn.json").read_text()),
            "tok_field": json.loads((E72W / "tok_field.json").read_text()), "tok_plain": json.loads((E69W / "tok_plain.json").read_text())}
    diff = lambda a, b, lo=0, hi=None: e64.interval(e64.blocks(bits[a][lo:hi] - bits[b][lo:hi]), e64.blocks(np.ones(len(bits[a][lo:hi]))))
    res = dict(protocol="references/wider_vectors_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, field=dict(FIELD), vector_numbers_a_side=DIM, controls="E73's tok_learn, E72's tok_field and E69's tok_plain, as frozen",
               arms={a: dict(bits_per_token=float(bits[a].mean()), **cost[a]) for a in bits},
               differences=dict(wide_minus_learn=diff("tok_wide", "tok_learn"), wide_minus_field=diff("tok_wide", "tok_field"), wide_minus_plain=diff("tok_wide", "tok_plain"),
                                wide_minus_learn_third_quarter=diff("tok_wide", "tok_learn", 0, 1 << 24), wide_minus_learn_last_quarter=diff("tok_wide", "tok_learn", 1 << 24, None)),
               by_block_of_2_22=[float((bits["tok_wide"][i : i + STEP] - bits["tok_learn"][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)])
    D, A = res["differences"], res["arms"]
    res["predictions"] = dict(wider=bool(D["wide_minus_learn"]["mean"] <= -0.02 and D["wide_minus_learn"]["hi"] < 0),
                              the_gain_does_not_fade=bool(-D["wide_minus_learn_last_quarter"]["mean"] >= 0.8 * -D["wide_minus_learn_third_quarter"]["mean"]),
                              cost=bool(A["tok_wide"]["cpu_seconds"] <= 1.6 * A["tok_learn"]["cpu_seconds"] and A["tok_wide"]["peak_gb"] <= 7.0))
    p = res["predictions"]
    res["decisions"] = dict(wider_vectors_in_the_next_learner_at_scale=bool(p["wider"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(differences=D, predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
