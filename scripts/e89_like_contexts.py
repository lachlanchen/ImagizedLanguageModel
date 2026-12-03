"""E89 (references/like_contexts_protocol.md): E78's learner (the learned field with a vector for each sign at each
time scale, cleared at passage ends) with counted views in which the farthest sign is known only by a few bits of where
its vector lies. Two arms reading the first 2^26 tokens of MiniMind's token stream (data/e65/tokens.raw) once; against
E78's frozen tok_svec_reset (and E69's tok_plain).

    tok_like   sixteen views: eight codes of 3, 4, 5, 6, 3, 4, 5, 6 bits; for each, the last two signs exact with the
               third back by its code, and the last sign exact with the second back by its code
    tok_one    the two views of the first code alone: one partition of the signs into eight classes

    python3 -W ignore scripts/e89_like_contexts.py tok_like     an arm (not run again once its bits are saved; resumes from data/e89/<arm>_state)
    python3 -W ignore scripts/e89_like_contexts.py              assemble references/evidence/e89_like_contexts/result.json
"""

import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer_next as mixer  # noqa: E402  (the library of E78 with the option `like`; the same bits with the option off)
import e64_view_mixer as e64  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402
import e77_pair_vectors as e77  # noqa: E402
import e78_scale_vectors as e78  # noqa: E402

WORK, E78W, E69W = ROOT / "data/e89", ROOT / "data/e78", ROOT / "data/e69"
EVID = ROOT / "references/evidence/e89_like_contexts"
N, FROM, BITS, STEP = e78.N, e78.FROM, e78.BITS, e78.STEP
FIELD, DIM = e78.FIELDS["tok_svec_reset"], e78.DIM
WIDTHS = [3, 4, 5, 6, 3, 4, 5, 6]
PLACES = [(3, (1, 2)), (2, (1,))]  # the sign known by its code, the signs known exactly
CODES = dict(tok_like=range(8), tok_one=range(1))
ARMS = tuple(CODES)


def table_of(arm):
    return mixer.views(**dict(e64.CHINESE["views"], like=[(c, place, back) for place, back in PLACES for c in CODES[arm]]))


def run(arm, n_tokens=N, work=WORK):
    """n_tokens and work are changed only by the check of resuming (`check`)."""
    assert arm in ARMS
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{arm}.npy"
    if out.exists():
        print(arm, "done already")
        return
    ids, first, n, line_end = e69.stream("tok")
    counts = np.bincount(first, minlength=n)
    S = e64.CHINESE
    vectors = mixer.neighbour_vectors(first, n)
    state = work / f"{arm}_state"
    e77.recover(state)
    if (state / "progress.json").exists() and not (state / "saving").exists() and (state / "part.npy").exists():  # resume after a restart of the machine
        m = mixer.Mixer.load(state)
        prog = json.loads((state / "progress.json").read_text())
        done, cpu0 = prog["done"], prog["cpu_seconds"]
        got = np.load(state / "part.npy")
    else:
        extra = dict(FIELD, field_vectors=mixer.neighbour_vectors(first, n, dim=DIM), like=mixer.like_codes(vectors, len(WIDTHS), WIDTHS))
        m = mixer.Mixer(mixer.tree_by_likeness(counts, vectors), table_of(arm), content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=BITS), **extra)
        done, cpu0 = 0, 0.0
        got = np.zeros(n_tokens, np.float32)
    step = min(STEP, n_tokens // 4)
    t0 = time.process_time()
    for a in range(done, n_tokens, step):
        got[a : a + step] = m.read(ids, a, a + step)
        print(json.dumps(dict(arm=arm, signs=a + step, last=round(float(got[a : a + step].mean()), 4), cpu_seconds=round(cpu0 + time.process_time() - t0))), flush=True)
        if a + step < n_tokens:  # a saved state after every step: the machine restarts without notice
            e77.checkpoint(m, state, got, dict(done=a + step, cpu_seconds=cpu0 + time.process_time() - t0))
    cpu = cpu0 + time.process_time() - t0
    np.save(work / f"{arm}.tmp.npy", got)
    (work / f"{arm}.tmp.npy").rename(out)
    shutil.rmtree(state, ignore_errors=True)
    (work / f"{arm}.json").write_text(json.dumps(dict(cpu_seconds=cpu, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, cells=int(m.start[-1]), views=int(len(m.table["chain"])))) + "\n")


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    src = dict(tok_like=WORK, tok_one=WORK, tok_svec_reset=E78W, tok_plain=E69W)
    bits = {a: np.load(d / f"{a}.npy").astype(np.float64)[FROM:] for a, d in src.items()}
    cost = {a: json.loads((d / f"{a}.json").read_text()) for a, d in src.items()}
    diff = lambda a, b, lo=0, hi=None: e64.interval(e64.blocks(bits[a][lo:hi] - bits[b][lo:hi]), e64.blocks(np.ones(len(bits[a][lo:hi]))))
    C = "tok_svec_reset"
    res = dict(protocol="references/like_contexts_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, field=dict(FIELD), code_widths=WIDTHS, places=[[p, list(b)] for p, b in PLACES],
               views_added={a: 2 * len(CODES[a]) for a in ARMS}, controls="E78's tok_svec_reset and E69's tok_plain: their frozen per-token bits",
               arms={a: dict(bits_per_token=float(bits[a].mean()), **cost[a]) for a in bits},
               differences=dict(like_minus_control=diff("tok_like", C), one_minus_control=diff("tok_one", C), like_minus_one=diff("tok_like", "tok_one"), like_minus_plain=diff("tok_like", "tok_plain"),
                                like_minus_control_third_quarter=diff("tok_like", C, 0, 1 << 24), like_minus_control_last_quarter=diff("tok_like", C, 1 << 24, None)),
               by_block_of_2_22={a: [float((bits[a][i : i + STEP] - bits[C][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)] for a in ARMS})
    D, A = res["differences"], res["arms"]
    res["predictions"] = dict(blurred_signs_help_beside_the_field=bool(D["like_minus_control"]["mean"] <= -0.03 and D["like_minus_control"]["hi"] < 0),
                              the_gain_does_not_fade=bool(-D["like_minus_control_last_quarter"]["mean"] >= 0.8 * -D["like_minus_control_third_quarter"]["mean"]),
                              several_codes_not_a_class=bool(-D["like_minus_control"]["mean"] >= 1.5 * -D["one_minus_control"]["mean"] and D["like_minus_one"]["hi"] < 0),
                              cost=bool(A["tok_like"]["cpu_seconds"] <= 1.4 * A[C]["cpu_seconds"] and A["tok_like"]["peak_gb"] <= A[C]["peak_gb"] + 0.6))
    p = res["predictions"]
    res["decisions"] = dict(views_of_blurred_signs_in_the_next_learner_at_scale=bool(p["blurred_signs_help_beside_the_field"]), several_codes_carry_the_gain_and_a_class_does_not=bool(p["several_codes_not_a_class"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(differences=D, predictions=p, decisions=res["decisions"]), indent=1))


def check():
    """Not part of the test: on the first 2^18 tokens, an arm stopped after its second step and resumed gives the bits
    of the arm run through, and an arm with no view of likeness gives E78's frozen bits."""
    import os

    tmp = ROOT / "data/e89_check"
    shutil.rmtree(tmp, ignore_errors=True)
    n = 1 << 18
    run("tok_like", n, tmp / "through")

    class Stop(Exception):
        pass

    real, calls = e77.checkpoint, [0]

    def stopping(*a):
        real(*a)
        calls[0] += 1
        if calls[0] == 2:
            raise Stop

    e77.checkpoint = stopping
    try:
        run("tok_like", n, tmp / "resumed")
    except Stop:
        pass
    e77.checkpoint = real
    run("tok_like", n, tmp / "resumed")
    a, b = np.load(tmp / "through/tok_like.npy"), np.load(tmp / "resumed/tok_like.npy")
    ids, first, nn, line_end = e69.stream("tok")
    counts = np.bincount(first, minlength=nn)
    m = mixer.Mixer(mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, nn)), mixer.views(**e64.CHINESE["views"]), content=mixer.content_signs(counts), page_sign=line_end,
                    **dict(e64.CHINESE["model"], bits=BITS), **dict(FIELD, field_vectors=mixer.neighbour_vectors(first, nn, dim=DIM)))
    c = m.read(ids, 0, n)
    frozen = np.load(E78W / "tok_svec_reset.npy", mmap_mode="r")[:n]
    print(json.dumps(dict(resumed_equals_through=bool(np.array_equal(a, b)), largest_difference=float(np.abs(a - b).max()), views=int(len(table_of("tok_like")["chain"])), views_one=int(len(table_of("tok_one")["chain"])),
                          without_likeness_equals_e78=bool(np.array_equal(c, np.asarray(frozen))), like_bits=round(float(a.mean()), 4), e78_bits=round(float(np.asarray(frozen).mean()), 4))))
    shutil.rmtree(tmp, ignore_errors=True)
    os.sync()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    elif (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    else:
        run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
