"""E72 (references/field_of_meaning_protocol.md): a field of meaning images, read by learned units. Two arms, each reading
the first 2^26 tokens of MiniMind's token stream (data/e65/tokens.raw) once, with E64's settings for Chinese and tables of
2^22 cells a view, as in E69; against E69's frozen arms tok_plain and tok_bag.

    tok_field       the field of the signs' company vectors at four rates, its shared readout and one per kind of last sign
    tok_field_bag   the same with the passage superposed (bag=16)

    python3 -W ignore scripts/e72_field_of_meaning.py <arm>   one arm (not run again once its bits are saved; resumes from data/e72/<arm>_state)
    python3 -W ignore scripts/e72_field_of_meaning.py         assemble references/evidence/e72_field_of_meaning/result.json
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

M, E65, WORK, E69W = ROOT / "data/minimind", ROOT / "data/e65", ROOT / "data/e72", ROOT / "data/e69"
EVID = ROOT / "references/evidence/e72_field_of_meaning"
N, FROM, BITS, STEP = 1 << 26, 1 << 25, 22, 1 << 22
FIELD = dict(field_scales=(0.5, 0.9, 0.98, 0.995), field_rate=0.1, field_gate_depth=7)
ARMS = ("tok_field", "tok_field_bag")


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
    if arm == "tok_field_bag":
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
    bits.update({a: np.load(E69W / f"{a}.npy").astype(np.float64)[FROM:] for a in ("tok_plain", "tok_bag")})
    cost = {a: json.loads((WORK / f"{a}.json").read_text()) for a in ARMS}
    cost.update({a: json.loads((E69W / f"{a}.json").read_text()) for a in ("tok_plain", "tok_bag")})
    diff = lambda a, b, lo=0, hi=None: e64.interval(e64.blocks(bits[a][lo:hi] - bits[b][lo:hi]), e64.blocks(np.ones(len(bits[a][lo:hi]))))
    res = dict(protocol="references/field_of_meaning_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, field=dict(FIELD), controls="E69's tok_plain and tok_bag, as frozen",
               arms={a: dict(bits_per_token=float(bits[a].mean()), **cost[a]) for a in bits},
               differences=dict(field_minus_plain=diff("tok_field", "tok_plain"), field_bag_minus_bag=diff("tok_field_bag", "tok_bag"), field_bag_minus_plain=diff("tok_field_bag", "tok_plain"),
                                field_minus_plain_third_quarter=diff("tok_field", "tok_plain", 0, 1 << 24), field_minus_plain_last_quarter=diff("tok_field", "tok_plain", 1 << 24, None)),
               by_block_of_2_22={k: [float((bits[a][i : i + STEP] - bits[b][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)] for k, (a, b) in dict(field=("tok_field", "tok_plain"), field_bag=("tok_field_bag", "tok_bag")).items()})
    D, A = res["differences"], res["arms"]
    res["predictions"] = dict(the_field=bool(D["field_minus_plain"]["mean"] <= -0.10 and D["field_minus_plain"]["hi"] < 0),
                              on_top_of_the_superposition=bool(D["field_bag_minus_bag"]["mean"] <= -0.08 and D["field_bag_minus_bag"]["hi"] < 0),
                              the_gain_does_not_fade=bool(-D["field_minus_plain_last_quarter"]["mean"] >= 0.8 * -D["field_minus_plain_third_quarter"]["mean"]),
                              cost=bool(all(A[a]["cpu_seconds"] <= 2 * A["tok_plain"]["cpu_seconds"] and A[a]["peak_gb"] <= 4.0 for a in ARMS)))
    p = res["predictions"]
    res["decisions"] = dict(the_field_joins_the_next_learner_at_scale=bool(p["the_field"] and p["on_top_of_the_superposition"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(differences=D, predictions=p, decisions=res["decisions"]), indent=1))


if __name__ == "__main__":
    if (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
