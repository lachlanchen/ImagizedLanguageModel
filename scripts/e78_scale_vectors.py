"""E78 (references/scale_vectors_protocol.md): E77's learned field (256 numbers a side, read through each sign's gains,
with pairs of signs) with a vector for each sign at each time scale, and the same with the field cleared at each passage's
end. Two arms reading the first 2^26 tokens of MiniMind's token stream (data/e65/tokens.raw) once; against E77's frozen
tok_pairs (and E76's tok_gain, E69's tok_plain).

    tok_svec         E77's tok_pairs with field_scale_vectors=True
    tok_svec_reset   tok_svec with field_reset=True

    python3 -W ignore scripts/e78_scale_vectors.py tok_svec         an arm (not run again once its bits are saved; resumes from data/e78/<arm>_state)
    python3 -W ignore scripts/e78_scale_vectors.py                  assemble references/evidence/e78_scale_vectors/result.json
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
import e75_wider_vectors as e75  # noqa: E402
import e76_sign_gains as e76  # noqa: E402
import e77_pair_vectors as e77  # noqa: E402

M, E65, WORK, E69W, E76W, E77W = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/e78", ROOT / "data/e69", ROOT / "data/e76", ROOT / "data/e77"
EVID = ROOT / "references/evidence/e78_scale_vectors"
N, FROM, BITS, STEP = 1 << 26, 1 << 25, 22, 1 << 22
DIM = e77.DIM
FIELDS = dict(tok_svec=dict(e77.FIELD, field_scale_vectors=True), tok_svec_reset=dict(e77.FIELD, field_scale_vectors=True, field_reset=True))
ARMS = tuple(FIELDS)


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
    extra = dict(FIELDS[arm], field_vectors=mixer.neighbour_vectors(first, n, dim=DIM))  # only the field's vectors are wider; the code of questions is built as before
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
    if not (ROOT / "references/evidence/e77_pair_vectors/result.json").exists():
        raise SystemExit("E77's tok_pairs, the control, is not frozen yet")
    EVID.mkdir(parents=True, exist_ok=True)
    src = dict(tok_svec=WORK, tok_svec_reset=WORK, tok_pairs=E77W, tok_gain=E76W, tok_plain=E69W)
    bits = {a: np.load(d / f"{a}.npy").astype(np.float64)[FROM:] for a, d in src.items()}
    cost = {a: json.loads((d / f"{a}.json").read_text()) for a, d in src.items()}
    diff = lambda a, b, lo=0, hi=None: e64.interval(e64.blocks(bits[a][lo:hi] - bits[b][lo:hi]), e64.blocks(np.ones(len(bits[a][lo:hi]))))
    res = dict(protocol="references/scale_vectors_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, fields={a: dict(f) for a, f in FIELDS.items()}, vector_numbers_a_side=DIM,
               controls="E77's tok_pairs, E76's tok_gain and E69's tok_plain: their frozen per-token bits",
               arms={a: dict(bits_per_token=float(bits[a].mean()), **cost[a]) for a in bits},
               differences=dict(svec_minus_pairs=diff("tok_svec", "tok_pairs"), svec_reset_minus_svec=diff("tok_svec_reset", "tok_svec"), svec_reset_minus_pairs=diff("tok_svec_reset", "tok_pairs"),
                                svec_minus_gain=diff("tok_svec", "tok_gain"), svec_reset_minus_plain=diff("tok_svec_reset", "tok_plain"),
                                svec_minus_pairs_third_quarter=diff("tok_svec", "tok_pairs", 0, 1 << 24), svec_minus_pairs_last_quarter=diff("tok_svec", "tok_pairs", 1 << 24, None)),
               by_block_of_2_22={a: [float((bits[a][i : i + STEP] - bits["tok_pairs"][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)] for a in ARMS})
    D, A = res["differences"], res["arms"]
    ok_cost = lambda a: bool(A[a]["cpu_seconds"] <= 1.15 * A["tok_pairs"]["cpu_seconds"] and A[a]["peak_gb"] <= A["tok_pairs"]["peak_gb"] + 0.4)
    res["predictions"] = dict(a_vector_a_scale_helps=bool(D["svec_minus_pairs"]["mean"] <= -0.02 and D["svec_minus_pairs"]["hi"] < 0),
                              the_gain_does_not_fade=bool(-D["svec_minus_pairs_last_quarter"]["mean"] >= 0.8 * -D["svec_minus_pairs_third_quarter"]["mean"]),
                              clearing_the_field_helps_on_top=bool(D["svec_reset_minus_svec"]["mean"] <= -0.008 and D["svec_reset_minus_svec"]["hi"] < 0),
                              cost=bool(ok_cost("tok_svec") and ok_cost("tok_svec_reset")))
    p = res["predictions"]
    res["decisions"] = dict(a_vector_a_scale_in_the_next_learner_at_scale=bool(p["a_vector_a_scale_helps"]), the_field_cleared_at_passage_ends_in_the_next_learner_at_scale=bool(p["clearing_the_field_helps_on_top"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(differences=D, predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
