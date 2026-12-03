"""E90 (references/candidates_protocol.md): E78's learner (the learned field with a vector for each sign at each time
scale, cleared at passage ends) with one more view at every question: what a short list of candidates, each scored at
once by its counts and by a field, says of the two sides (ilm/candidates.py; IlmTheory/Overlap.lean). Two arms reading
the first 2^26 tokens of MiniMind's token stream (data/e65/tokens.raw) once; against E78's frozen tok_svec_reset.

    tok_cand          the part as described: followers of the last one, two and three signs (64, 32, 16; two places a
                      context), scored by their counts and by the field (vectors of signs, of pairs of neighbouring
                      signs, and of each sign at each rate)
    tok_cand_counts   the same lists scored by their counts alone (no field): the control of what the lists themselves add

The part reads a piece of the text first (scoring every sign before learning from it) and keeps, for the sign that
came, its candidates' mass on either side of every question on that sign's path; the learner then reads the same piece
with those masses as one more input of its join. Both are saved together after every step.

ilm/mixer_next.py is bound by E89 and E89b and is not changed: the learner's kernel with the input added is written to
data/e90/mixer_cand.py from it by the replacements listed below, each of which must occur exactly once.

    python3 -W ignore scripts/e90_candidates.py tok_cand     an arm (not run again once its bits are saved; resumes from data/e90/<arm>_state)
    python3 -W ignore scripts/e90_candidates.py check        not part of the test: resuming, and that the masses do not depend on the answer
    python3 -W ignore scripts/e90_candidates.py              assemble references/evidence/e90_candidates/result.json
"""

import hashlib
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
from ilm import candidates  # noqa: E402
import e64_view_mixer as e64  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402
import e77_pair_vectors as e77  # noqa: E402
import e78_scale_vectors as e78  # noqa: E402

WORK, E78W, E69W = ROOT / "data/e90", ROOT / "data/e78", ROOT / "data/e69"
EVID = ROOT / "references/evidence/e90_candidates"
N, FROM, BITS, STEP = e78.N, e78.FROM, e78.BITS, e78.STEP
FIELD, DIM = e78.FIELDS["tok_svec_reset"], e78.DIM
PART = dict(keep=(64, 32, 16), dim=64, scales=(0.5, 0.9, 0.98, 0.995), bits=(22, 22), steps=(0.05, 0.02, 0.05), learn_back=16, seed=0, places=2, pairs=18, scale_vectors=True)
ARMS = dict(tok_cand=True, tok_cand_counts=False)  # with the field, without
PIECE = 1 << 20  # signs whose masses are held at a time

EDITS = [
    # one more input of the join
    ("    NI = V + 3 + R + (4 if B > 0 else 0) + 4 * FAM + (4 if WB > 0 else 0) + FLD + TOP  #",
     "    NI = V + 3 + R + (4 if B > 0 else 0) + 4 * FAM + (4 if WB > 0 else 0) + FLD + TOP + 1  #"),
    ("+ (1 if (int(field_topics) and len(self.fdec)) else 0), tree[\"nodes\"], int(chain.sum())",
     "+ (1 if (int(field_topics) and len(self.fdec)) else 0) + 1, tree[\"nodes\"], int(chain.sum())"),
    ("                x[NI - 1 - TOP] = _clip(s0 + zf, 14.0)\n", "                x[NI - 2 - TOP] = _clip(s0 + zf, 14.0)\n"),
    ("                    x[NI - 1] = _st(pm)\n", "                    x[NI - 2] = _st(pm)\n"),
    ("    x = np.zeros(NI)\n", "    x = np.zeros(NI)\n    c_other, reach = 0.0, 1.0\n"),
    # what the part says at this question: its candidates' mass on the two sides, and what it holds for another sign laid
    # on the sides as the bare estimate lays it, in proportion to the learner's probability of the answers so far
    ("            ia = j\n            ib = top * MB + (mb if agree else 0)\n",
     "            if d == 0:\n                c_other = max(1.0 - rnd[t - begin, 0] - rnd[t - begin, 1], 0.0)\n                reach = 1.0\n"
     "            oth = c_other * reach\n"
     "            pv_ = (rnd[t - begin, 2 * d] + oth * _sq(s0)) / (rnd[t - begin, 2 * d] + rnd[t - begin, 2 * d + 1] + oth + 1e-12)\n"
     "            if pv_ < 1e-6:\n                pv_ = 1e-6\n            if pv_ > 1 - 1e-6:\n                pv_ = 1 - 1e-6\n"
     "            x[NI - 1] = _st(pv_)\n"
     "            ia = j\n            ib = top * MB + (mb if agree else 0)\n"),
    ("            total -= np.log2(pf) if y == 1 else np.log2(1.0 - pf)\n",
     "            total -= np.log2(pf) if y == 1 else np.log2(1.0 - pf)\n            reach *= pf if y == 1 else 1.0 - pf\n"),
    # the masses travel in the place of the random numbers, which reading does not use (this kernel reads; it does not write)
    ("        return self._go(ids, begin, len(ids) if end is None else end, len(ids) + 1, np.zeros((1, 1)), 1.0, aux, learn)\n",
     "        return self._go(ids, begin, len(ids) if end is None else end, len(ids) + 1, EXT, 1.0, aux, learn)\n"),
    ("\n@njit(cache=True)\ndef _st(p):", "\nEXT = None  # the masses of the piece being read, one row a sign from `begin`\n\n\n@njit(cache=True)\ndef _st(p):"),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kernel():
    src = (ROOT / "ilm/mixer_next.py").read_text()
    for a, b in EDITS:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / "mixer_cand.py"
    if not f.exists() or f.read_text() != src:
        f.write_text(src)
    if str(WORK) not in sys.path:
        sys.path.insert(0, str(WORK))
    import mixer_cand

    return mixer_cand


class Both:
    """The learner, the part, and what the part said of each sign read (its own bits, whether the sign was a candidate,
    how many candidates there were), saved together."""

    def __init__(self, m, part, said):
        self.m, self.part, self.said = m, part, said

    def save(self, folder):
        self.m.save(folder)
        self.part.save(folder)
        np.savez_compressed(Path(folder) / "said.npz", **self.said)


def run(arm, n_tokens=N, work=WORK, piece=PIECE):
    """n_tokens, work and piece are changed only by the check of resuming (`check`)."""
    assert arm in ARMS
    K = kernel()
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{arm}.npy"
    if out.exists():
        print(arm, "done already")
        return
    ids, first, n, line_end = e69.stream("tok")
    counts = np.bincount(first, minlength=n)
    S = e64.CHINESE
    state = work / f"{arm}_state"
    e77.recover(state)
    if (state / "progress.json").exists() and not (state / "saving").exists() and (state / "part.npy").exists():  # resume after a restart of the machine
        m = K.Mixer.load(state)
        part = candidates.Candidates.load(state)
        prog = json.loads((state / "progress.json").read_text())
        done, cpu0 = prog["done"], prog["cpu_seconds"]
        got = np.load(state / "part.npy")
        z = np.load(state / "said.npz")
        said = {k: z[k] for k in z.files}
    else:
        m = K.Mixer(K.tree_by_likeness(counts, K.neighbour_vectors(first, n)), K.views(**S["views"]), content=K.content_signs(counts), page_sign=line_end,
                    **dict(S["model"], bits=BITS), **dict(FIELD, field_vectors=K.neighbour_vectors(first, n, dim=DIM)))
        part = candidates.Candidates(n, line_end, field=ARMS[arm], **PART)
        done, cpu0 = 0, 0.0
        got = np.zeros(n_tokens, np.float32)
        said = dict(bits=np.zeros(n_tokens, np.float16), among=np.zeros(n_tokens, np.uint8), size=np.zeros(n_tokens, np.uint8))
    both = Both(m, part, said)
    step = min(STEP, n_tokens // 4)
    t0 = time.process_time()
    for a in range(done, n_tokens, step):
        for b in range(a, a + step, piece):
            e = min(b + piece, a + step)
            now = part.read(ids, b, e, m.tree)
            K.EXT = now["masses"]
            got[b:e] = m.read(ids, b, e)
            said["bits"][b:e], said["among"][b:e], said["size"][b:e] = now["bits"], now["among"], np.minimum(now["size"], 255)
        print(json.dumps(dict(arm=arm, signs=a + step, last=round(float(got[a : a + step].mean()), 4), among=round(float(said["among"][a : a + step].mean()), 4), cpu_seconds=round(cpu0 + time.process_time() - t0))), flush=True)
        if a + step < n_tokens:  # a saved state after every step: the machine restarts without notice
            e77.checkpoint(both, state, got, dict(done=a + step, cpu_seconds=cpu0 + time.process_time() - t0))
    cpu = cpu0 + time.process_time() - t0
    np.save(work / f"{arm}.tmp.npy", got)
    np.savez_compressed(work / f"{arm}_said.npz", **said)
    (work / f"{arm}.tmp.npy").rename(out)
    shutil.rmtree(state, ignore_errors=True)
    (work / f"{arm}.json").write_text(json.dumps(dict(cpu_seconds=cpu, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, cells=int(m.start[-1]), views=int(len(m.table["chain"])), part_gb=part.gigabytes(),
                                                      sha256={"ilm/mixer_next.py": digest(ROOT / "ilm/mixer_next.py"), "ilm/candidates.py": digest(ROOT / "ilm/candidates.py"), "data/e90/mixer_cand.py": digest(WORK / "mixer_cand.py")})) + "\n")


def assemble():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    src = dict(tok_cand=WORK, tok_cand_counts=WORK, tok_svec_reset=E78W, tok_plain=E69W)
    bits = {a: np.load(d / f"{a}.npy").astype(np.float64)[FROM:] for a, d in src.items()}
    cost = {a: json.loads((d / f"{a}.json").read_text()) for a, d in src.items()}
    diff = lambda a, b, lo=0, hi=None: e64.interval(e64.blocks(bits[a][lo:hi] - bits[b][lo:hi]), e64.blocks(np.ones(len(bits[a][lo:hi]))))
    C = "tok_svec_reset"
    res = dict(protocol="references/candidates_protocol.md", signs_read=N, measured=dict(first=FROM, last=N - 1), cells_log2=BITS, field=dict(FIELD), part={k: list(v) if isinstance(v, tuple) else v for k, v in PART.items()},
               controls="E78's tok_svec_reset and E69's tok_plain: their frozen per-token bits",
               arms={a: dict(bits_per_token=float(bits[a].mean()), **cost[a]) for a in bits},
               differences=dict(cand_minus_control=diff("tok_cand", C), counts_minus_control=diff("tok_cand_counts", C), cand_minus_counts=diff("tok_cand", "tok_cand_counts"), cand_minus_plain=diff("tok_cand", "tok_plain"),
                                cand_minus_control_third_quarter=diff("tok_cand", C, 0, 1 << 24), cand_minus_control_last_quarter=diff("tok_cand", C, 1 << 24, None)),
               by_block_of_2_22={a: [float((bits[a][i : i + STEP] - bits[C][i : i + STEP]).mean()) for i in range(0, N - FROM, STEP)] for a in ARMS})
    res["the_part_alone"] = {}
    for a in ARMS:
        z = np.load(WORK / f"{a}_said.npz")
        own, among, size = (z[k][FROM:].astype(np.float64) for k in ("bits", "among", "size"))
        inside = among == 1
        res["the_part_alone"][a] = dict(sign_among_the_candidates=float(inside.mean()), candidates_mean=float(size.mean()), part_bits_where_among=float(own[inside].mean()), control_bits_where_among=float(bits[C][inside].mean()),
                                        arm_minus_control_where_among=float((bits[a] - bits[C])[inside].mean()), arm_minus_control_where_not=float((bits[a] - bits[C])[~inside].mean()))
    D, A = res["differences"], res["arms"]
    res["predictions"] = dict(candidates_help_beside_the_field=bool(D["cand_minus_control"]["mean"] <= -0.10 and D["cand_minus_control"]["hi"] < 0),
                              the_gain_does_not_fade=bool(-D["cand_minus_control_last_quarter"]["mean"] >= 0.8 * -D["cand_minus_control_third_quarter"]["mean"]),
                              scoring_by_the_field_carries_it=bool(-D["cand_minus_control"]["mean"] >= 2.0 * -D["counts_minus_control"]["mean"] and D["cand_minus_counts"]["hi"] < 0),
                              cost=bool(A["tok_cand"]["cpu_seconds"] <= 1.8 * A[C]["cpu_seconds"] and A["tok_cand"]["peak_gb"] <= A[C]["peak_gb"] + 2.6))
    p = res["predictions"]
    res["decisions"] = dict(candidates_in_the_next_learner_at_scale=bool(p["candidates_help_beside_the_field"]), the_gain_is_the_scoring_sign_by_sign_and_not_the_lists=bool(p["scoring_by_the_field_carries_it"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(differences=D, predictions=p, decisions=res["decisions"]), indent=1))


def check():
    """Not part of the test. On the first 2^18 tokens: an arm stopped after its second step and resumed gives the bits of
    the arm run through; and the masses the part hands over at a question do not change when the sign that came is
    exchanged for another that shares the answers before that question."""
    import os

    tmp = ROOT / "data/e90_check"
    shutil.rmtree(tmp, ignore_errors=True)
    n = 1 << 18
    run("tok_cand", n, tmp / "through", 1 << 14)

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
        run("tok_cand", n, tmp / "resumed", 1 << 15)  # other pieces as well
    except Stop:
        pass
    e77.checkpoint = real
    run("tok_cand", n, tmp / "resumed", 1 << 15)
    a, b = np.load(tmp / "through/tok_cand.npy"), np.load(tmp / "resumed/tok_cand.npy")
    pa, pb = (np.load(tmp / f"{w}/tok_cand_said.npz") for w in ("through", "resumed"))
    ids, first, nn, line_end = e69.stream("tok")
    K = kernel()
    tree = K.tree_by_likeness(np.bincount(first, minlength=nn), K.neighbour_vectors(first, nn))
    T = np.asarray(ids[:n], np.int64)
    rng = np.random.default_rng(0)
    same, tried = True, 0
    for _ in range(40):
        t = int(rng.integers(n // 2, n))
        y = int(T[t])
        z = -1
        for _ in range(400):
            w = int(rng.integers(nn))
            if w != y and tree["length"][w] > 2 and tree["node"][w, 2] == tree["node"][y, 2]:
                z = w
                break
        if z < 0:
            continue
        shared = 0
        while shared < min(tree["length"][y], tree["length"][z]) and tree["node"][y, shared] == tree["node"][z, shared]:
            shared += 1

        def said(sign):
            q = candidates.Candidates(nn, line_end, **dict(PART, bits=(16, 16)))
            T2 = T[t - 4096 : t + 1].copy()
            T2[-1] = sign
            return q.read(T2, 0, len(T2), tree)["masses"][-1]

        same &= bool(np.array_equal(said(y)[: 2 * shared], said(z)[: 2 * shared]))
        tried += 1
    frozen = np.asarray(np.load(E78W / "tok_svec_reset.npy", mmap_mode="r")[:n])
    print(json.dumps(dict(resumed_equals_through=bool(np.array_equal(a, b) and all(np.array_equal(pa[k], pb[k]) for k in pa.files)), largest_difference=float(np.abs(a - b).max()),
                          masses_do_not_depend_on_the_answer=same, pairs_tried=tried, with_the_part_bits=round(float(a.mean()), 4), e78_bits=round(float(frozen.mean()), 4),
                          sign_among_the_candidates=round(float(pa["among"].mean()), 4))))
    shutil.rmtree(tmp, ignore_errors=True)
    os.sync()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    elif (EVID / "result.json").exists():
        raise SystemExit("Frozen result present")
    else:
        run(sys.argv[1]) if len(sys.argv) > 1 else assemble()
