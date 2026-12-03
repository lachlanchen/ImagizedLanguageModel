"""E89b (references/like_contexts_parts_protocol.md): what the gain of E89's blurred views is made of. E89's arm
tok_like with nothing changed but the eight codes by which the far sign of each of the sixteen views is known:

    tok_random   3, 4, 5, 6, 3, 4, 5, 6 bits of a vector drawn at random for each sign: partitions that know nothing
    tok_const    every sign the code 0: the far sign dropped (sixteen more tables of the two shorter contexts)
    tok_exact    the sign itself: the far sign kept (sixteen more tables of the two exact contexts, each hashed its own way)

Each reads the first 2^26 tokens of MiniMind's token stream once; measured on tokens 2^25 to 2^26 against E78's frozen
tok_svec_reset and E89's tok_like. The steps of an arm are those of scripts/e89_like_contexts.py (`run` there), which
this script imports and does not change; `check` shows that they give the same bits.

    python3 -W ignore scripts/e89b_parts_of_the_gain.py tok_random   an arm (not run again once its bits are saved; resumes from data/e89b/<arm>_state)
    python3 -W ignore scripts/e89b_parts_of_the_gain.py              assemble references/evidence/e89b_parts_of_the_gain/result.json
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
from ilm import mixer_next as mixer  # noqa: E402
import e64_view_mixer as e64  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402
import e77_pair_vectors as e77  # noqa: E402
import e89_like_contexts as e89  # noqa: E402

WORK = ROOT / "data/e89b"
EVID = ROOT / "references/evidence/e89b_parts_of_the_gain"
N, FROM, BITS, STEP = e89.N, e89.FROM, e89.BITS, e89.STEP
ARMS = ("tok_random", "tok_const", "tok_exact")
CONTROL, LIKE = "tok_svec_reset", "tok_like"


def codes_of(arm, vectors):
    """The eight codes of every sign. `tok_like` (E89's codes) is here for the check only."""
    k, n = len(e89.WIDTHS), len(vectors)
    if arm == "tok_like":
        return mixer.like_codes(vectors, k, e89.WIDTHS)
    if arm == "tok_random":
        return mixer.like_codes(np.random.default_rng(99).standard_normal(vectors.shape), k, e89.WIDTHS)
    if arm == "tok_const":
        return np.zeros((k, n), np.int32)
    if arm == "tok_exact":
        return np.tile(np.arange(n, dtype=np.int32), (k, 1))
    raise ValueError(arm)


def run(arm, n_tokens=N, work=WORK):
    """As e89.run with the codes of this arm. n_tokens and work are changed only by `check`."""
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
        extra = dict(e89.FIELD, field_vectors=mixer.neighbour_vectors(first, n, dim=e89.DIM), like=codes_of(arm, vectors))
        m = mixer.Mixer(mixer.tree_by_likeness(counts, vectors), e89.table_of("tok_like"), content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=BITS), **extra)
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
    e89_result = e89.EVID / "result.json"
    if not e89_result.exists():
        raise SystemExit("E89 is not assembled yet")
    EVID.mkdir(parents=True, exist_ok=True)
    src = {CONTROL: e89.E78W, LIKE: e89.WORK, **{a: WORK for a in ARMS}}
    bits = {a: np.load(d / f"{a}.npy").astype(np.float64)[FROM:] for a, d in src.items()}
    cost = {a: json.loads((d / f"{a}.json").read_text()) for a, d in src.items()}
    diff = lambda a, b: e64.interval(e64.blocks(bits[a] - bits[b]), e64.blocks(np.ones(len(bits[a]))))
    gain = {a: float(bits[CONTROL].mean() - bits[a].mean()) for a in (LIKE,) + ARMS}
    ends = max(("tok_exact", "tok_const"), key=gain.get)
    parts = dict(more_views=gain[ends], the_better_end=ends, blurring=gain["tok_random"] - gain[ends], likeness=gain[LIKE] - gain["tok_random"])
    res = dict(protocol="references/like_contexts_parts_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, code_widths=e89.WIDTHS, places=[[p, list(b)] for p, b in e89.PLACES],
               controls="E78's tok_svec_reset (frozen per-token bits) and E89's tok_like",
               arms={a: dict(bits_per_token=float(bits[a].mean()), **cost[a]) for a in bits},
               gain_against_the_control=gain, parts_of_the_gain_of_tok_like=parts,
               shares={k: parts[k] / gain[LIKE] for k in ("more_views", "blurring", "likeness")},
               differences=dict({f"{a}_minus_control": diff(a, CONTROL) for a in (LIKE,) + ARMS}, random_minus_exact=diff("tok_random", "tok_exact"), random_minus_const=diff("tok_random", "tok_const"),
                                like_minus_random=diff(LIKE, "tok_random"), const_minus_exact=diff("tok_const", "tok_exact")),
               by_block_of_2_22={a: [float((bits[a][i : i + STEP] - bits[CONTROL][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)] for a in (LIKE,) + ARMS})
    D = res["differences"]
    res["predictions"] = dict(more_views_are_the_larger_part=bool(parts["more_views"] >= 0.5 * gain[LIKE]),
                              blurring_adds_to_either_end=bool(D["random_minus_exact"]["hi"] < 0 and D["random_minus_const"]["hi"] < 0),
                              likeness_is_there_and_the_smaller_part=bool(D["like_minus_random"]["hi"] < 0 and parts["likeness"] <= 0.25 * gain[LIKE]))
    p = res["predictions"]
    e89_joins = bool(json.loads(e89_result.read_text())["decisions"]["views_of_blurred_signs_in_the_next_learner_at_scale"])
    res["decisions"] = dict(most_of_the_gain_is_what_more_views_of_either_end_give=p["more_views_are_the_larger_part"],
                            a_blurred_sign_is_better_than_the_sign_kept_or_dropped=p["blurring_adds_to_either_end"],
                            e89_decided_that_the_views_join=e89_joins,
                            views_of_blurred_signs_in_the_next_learner_at_scale=bool(e89_joins and p["blurring_adds_to_either_end"]),
                            likeness_adds_nothing_measurable_beside_the_field=bool(D["like_minus_random"]["hi"] >= 0),
                            likeness_is_more_than_a_quarter=bool(D["like_minus_random"]["hi"] < 0 and parts["likeness"] > 0.25 * gain[LIKE]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(gain=gain, parts=parts, differences=D, predictions=p, decisions=res["decisions"]), indent=1))


def check():
    """Not part of the test: on the first 2^18 tokens, this script's steps with E89's codes give the bits of E89's own
    steps; an arm stopped after its second step and resumed gives the bits of the arm run through; and the three arms'
    codes are what the protocol says."""
    import os

    tmp = ROOT / "data/e89b_check"
    shutil.rmtree(tmp, ignore_errors=True)
    n = 1 << 18
    e89.run("tok_like", n, tmp / "e89")
    run("tok_like", n, tmp / "here")
    run("tok_random", n, tmp / "through")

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
        run("tok_random", n, tmp / "resumed")
    except Stop:
        pass
    e77.checkpoint = real
    run("tok_random", n, tmp / "resumed")
    a, b = np.load(tmp / "e89/tok_like.npy"), np.load(tmp / "here/tok_like.npy")
    c, d = np.load(tmp / "through/tok_random.npy"), np.load(tmp / "resumed/tok_random.npy")
    ids, first, nn, _ = e69.stream("tok")
    vectors = mixer.neighbour_vectors(first, nn)
    R, K, X = codes_of("tok_random", vectors), codes_of("tok_const", vectors), codes_of("tok_exact", vectors)
    print(json.dumps(dict(same_steps_as_e89=bool(np.array_equal(a, b)), resumed_equals_through=bool(np.array_equal(c, d)), like_bits=round(float(a.mean()), 4), random_bits=round(float(c.mean()), 4),
                          random_codes_differ_from_company=bool((R != codes_of("tok_like", vectors)).any()), random_classes=[int(len(np.unique(r))) for r in R],
                          const_is_one_class=bool((K == 0).all()), exact_is_the_sign=bool((X == np.arange(nn)).all()), shapes=[list(R.shape), list(K.shape), list(X.shape)])))
    shutil.rmtree(tmp, ignore_errors=True)
    os.sync()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    elif (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    elif len(sys.argv) > 1:
        assert sys.argv[1] in ARMS, sys.argv[1]
        run(sys.argv[1])
    else:
        assemble()
