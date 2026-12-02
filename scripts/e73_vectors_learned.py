"""E73 (references/vectors_learned_while_reading_protocol.md): the field of E72 with the signs' vectors learned while
reading. Two arms, each reading the first 2^26 tokens of MiniMind's token stream (data/e65/tokens.raw) once, with E72's
settings; against E72's frozen arms tok_field and tok_field_bag (and E69's tok_plain).

    tok_learn       E72's tok_field, the vectors of the last 16 signs learning (field_learn=16, step 0.01)
    tok_learn_bag   E72's tok_field_bag, the same

    python3 -W ignore scripts/e73_vectors_learned.py <arm>   one arm (not run again once its bits are saved; resumes from data/e73/<arm>_state)
    python3 -W ignore scripts/e73_vectors_learned.py         assemble references/evidence/e73_vectors_learned/result.json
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

M, E65, WORK, E69W, E72W = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/e73", ROOT / "data/e69", ROOT / "data/e72"
EVID = ROOT / "references/evidence/e73_vectors_learned"
N, FROM, BITS, STEP = 1 << 26, 1 << 25, 22, 1 << 22
FIELD = dict(e72.FIELD, field_learn=16, field_vector_rate=0.01)
ARMS = ("tok_learn", "tok_learn_bag")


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
    extra = dict(FIELD, field_vectors=mixer.neighbour_vectors(first, n))
    if arm == "tok_learn_bag":
        extra.update(e69.BAG)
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
    bits = {a: np.load(WORK / f"{a}.npy").astype(np.float64)[FROM:] for a in ARMS}
    bits.update({a: np.load(E72W / f"{a}.npy").astype(np.float64)[FROM:] for a in ("tok_field", "tok_field_bag")})
    bits["tok_plain"] = np.load(E69W / "tok_plain.npy").astype(np.float64)[FROM:]
    cost = {a: json.loads((WORK / f"{a}.json").read_text()) for a in ARMS}
    cost.update({a: json.loads((E72W / f"{a}.json").read_text()) for a in ("tok_field", "tok_field_bag")})
    cost["tok_plain"] = json.loads((E69W / "tok_plain.json").read_text())
    diff = lambda a, b, lo=0, hi=None: e64.interval(e64.blocks(bits[a][lo:hi] - bits[b][lo:hi]), e64.blocks(np.ones(len(bits[a][lo:hi]))))
    res = dict(protocol="references/vectors_learned_while_reading_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, field=dict(FIELD), controls="E72's tok_field and tok_field_bag and E69's tok_plain, as frozen",
               arms={a: dict(bits_per_token=float(bits[a].mean()), **cost[a]) for a in bits},
               differences=dict(learn_minus_field=diff("tok_learn", "tok_field"), learn_bag_minus_field_bag=diff("tok_learn_bag", "tok_field_bag"), learn_minus_plain=diff("tok_learn", "tok_plain"), learn_bag_minus_plain=diff("tok_learn_bag", "tok_plain"),
                                learn_minus_field_third_quarter=diff("tok_learn", "tok_field", 0, 1 << 24), learn_minus_field_last_quarter=diff("tok_learn", "tok_field", 1 << 24, None)),
               by_block_of_2_22={k: [float((bits[a][i : i + STEP] - bits[b][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)] for k, (a, b) in dict(learn=("tok_learn", "tok_field"), learn_bag=("tok_learn_bag", "tok_field_bag")).items()})
    D, A = res["differences"], res["arms"]
    res["predictions"] = dict(the_vectors_learned=bool(D["learn_minus_field"]["mean"] <= -0.06 and D["learn_minus_field"]["hi"] < 0),
                              with_the_passage_superposed=bool(D["learn_bag_minus_field_bag"]["mean"] <= -0.05 and D["learn_bag_minus_field_bag"]["hi"] < 0),
                              the_gain_does_not_fade=bool(-D["learn_minus_field_last_quarter"]["mean"] >= 0.8 * -D["learn_minus_field_third_quarter"]["mean"]),
                              cost=bool(all(A[a]["cpu_seconds"] <= 1.5 * A[b]["cpu_seconds"] and A[a]["peak_gb"] <= 4.5 for a, b in (("tok_learn", "tok_field"), ("tok_learn_bag", "tok_field_bag")))))
    p = res["predictions"]
    res["decisions"] = dict(learned_vectors_join_the_next_learner_at_scale=bool(p["the_vectors_learned"] and p["with_the_passage_superposed"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(differences=D, predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
