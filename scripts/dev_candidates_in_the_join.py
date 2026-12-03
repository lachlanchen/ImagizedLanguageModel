"""Development, not a registered test: the candidates' part inside the learner's own join.

scripts/dev_candidates_sign_by_sign.py builds a part that scores a few candidates sign by sign with a field, and
mixes it with the learner from outside, linearly: the weakest join. Here the part enters the learner's join as one
more view. At every question on a sign's path the part says how its candidates' mass falls on the two sides, and
what it holds for "another sign" is laid on the sides as the bare estimate of the question lays it, in proportion to
the learner's probability of having come this far:

    view  =  (m_yes + o r b) / (m_yes + m_no + o r),      o: the part's mass for another sign, r: the learner's
                                                           probability of the answers so far, b: the bare estimate

(IlmTheory/Overlap.lean, overCandidates: a product over candidates is a view again). The part is trained apart, on
its own loss, in a first pass; its two masses at every question of the path of the sign that came are kept, and the
learner of E78 (tok_svec_reset) reads them as one more input of its join in a second pass. A view may be given any
value that does not depend on the answer: the masses at a question depend on the answers before it only.

ilm/mixer_next.py is bound by E89 and E89b and is not changed: a copy with the input added is written to
data/dev/candidates/mixer_cand.py and the development arm f_base of scripts/dev_like_contexts.py is run with it.

    python3 -W ignore scripts/dev_candidates_in_the_join.py field 22     the part with its field
    python3 -W ignore scripts/dev_candidates_in_the_join.py counts 22    the part without a field (the control)
    python3 -W ignore scripts/dev_candidates_in_the_join.py field 22 64 32 16     with longer lists of followers
    python3 -W ignore scripts/dev_candidates_in_the_join.py pieces 24             the loop of scripts/e90_candidates.py (the part of
                                                                                  ilm/candidates.py and the learner piece by piece, lists
                                                                                  of 64, 32, 16), nothing saved on the way: a length the
                                                                                  form above cannot hold in memory

against E78's frozen tok_svec_reset. Results are added to references/evidence/candidates_sign_by_sign/in_the_join.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/dev/candidates"
OUT = ROOT / "references/evidence/candidates_sign_by_sign/in_the_join.json"

EDITS = [
    # one more input of the join
    ("    NI = V + 3 + R + (4 if B > 0 else 0) + 4 * FAM + (4 if WB > 0 else 0) + FLD + TOP  #",
     "    NI = V + 3 + R + (4 if B > 0 else 0) + 4 * FAM + (4 if WB > 0 else 0) + FLD + TOP + 1  #"),
    ("+ (1 if (int(field_topics) and len(self.fdec)) else 0), tree[\"nodes\"], int(chain.sum())",
     "+ (1 if (int(field_topics) and len(self.fdec)) else 0) + 1, tree[\"nodes\"], int(chain.sum())"),
    ("                x[NI - 1 - TOP] = _clip(s0 + zf, 14.0)\n", "                x[NI - 2 - TOP] = _clip(s0 + zf, 14.0)\n"),
    ("                    x[NI - 1] = _st(pm)\n", "                    x[NI - 2] = _st(pm)\n"),
    ("    x = np.zeros(NI)\n", "    x = np.zeros(NI)\n    c_other, reach = 0.0, 1.0\n"),
    # what the part says at this question
    ("            ia = j\n            ib = top * MB + (mb if agree else 0)\n",
     "            if d == 0:\n                c_other = max(1.0 - rnd[t, 0] - rnd[t, 1], 0.0)\n                reach = 1.0\n"
     "            oth = c_other * reach\n"
     "            pv_ = (rnd[t, 2 * d] + oth * _sq(s0)) / (rnd[t, 2 * d] + rnd[t, 2 * d + 1] + oth + 1e-12)\n"
     "            if pv_ < 1e-6:\n                pv_ = 1e-6\n            if pv_ > 1 - 1e-6:\n                pv_ = 1 - 1e-6\n"
     "            x[NI - 1] = _st(pv_)\n"
     "            ia = j\n            ib = top * MB + (mb if agree else 0)\n"),
    ("            total -= np.log2(pf) if y == 1 else np.log2(1.0 - pf)\n",
     "            total -= np.log2(pf) if y == 1 else np.log2(1.0 - pf)\n            reach *= pf if y == 1 else 1.0 - pf\n"),
    # the masses travel in the place of the random numbers, which reading does not use
    ("        return self._go(ids, begin, len(ids) if end is None else end, len(ids) + 1, np.zeros((1, 1)), 1.0, aux, learn)\n",
     "        return self._go(ids, begin, len(ids) if end is None else end, len(ids) + 1, EXT, 1.0, aux, learn)\n"),
]


def kernel():
    src = (ROOT / "ilm/mixer_next.py").read_text()
    for a, b in EDITS:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    src = src.replace("\n@njit(cache=True)\ndef _st(p):", "\nEXT = None\n\n\n@njit(cache=True)\ndef _st(p):", 1)
    assert "EXT = None" in src
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / "mixer_cand.py"
    if not f.exists() or f.read_text() != src:
        f.write_text(src)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(WORK))
    import mixer_cand

    return mixer_cand


def main(arm, lg, m1=16, m2=8, m3=4):
    """m1, m2, m3: the followers kept for the last one, two and three signs."""
    assert arm in ("field", "counts")
    t0 = time.process_time()
    m = kernel()
    import dev_candidates_sign_by_sign as part
    import dev_like_contexts as d

    N = 1 << lg
    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    n, end = info["signs"], info["line_end_token"]
    T = np.asarray(np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[:N], np.int64)
    B = np.asarray(np.load(ROOT / "data/e78/tok_svec_reset.npy", mmap_mode="r")[:N], np.float32)
    first = np.load(ROOT / "data/minimind/train_tokens.npy").astype(np.int64)
    tree = m.tree_by_likeness(np.bincount(first, minlength=n), m.neighbour_vectors(first, n))  # the tree the learner is given below
    ext = np.zeros((N, 2 * int(tree["length"].max())), np.float32)
    mix = part.run(T, B, n, end, part.DIM, part.SCALES, arm == "field", 0.05, 0.02, 0.05, 22, 22, 16, 0, tree["node"], tree["bit"], tree["length"], ext, m1, m2, m3, 0, 0, False, False)[0]
    t1 = time.process_time()
    m.EXT = ext
    d.mixer, d.OUT = m, WORK
    name = "f_base"
    got_file = WORK / f"{name}_{lg}.npy"
    if got_file.exists():
        got_file.unlink()
    d.main(name, lg)
    got = np.load(got_file).astype(np.float64)
    got_file.rename(WORK / f"join_{arm}_{lg}_{m1}.npy")
    h = N // 2
    dd = (got - B)[h:]
    blocks = dd.reshape(-1, 1 << 14).mean(1)
    row = dict(arm=arm, log2_tokens=lg, followers_kept=[m3, m2, m1], learner_second_half=round(float(B[h:].mean()), 4), with_the_part_second_half=round(float(got[h:].mean()), 4),
               difference_second_half=round(float(dd.mean()), 4), standard_error=round(float(blocks.std(ddof=1) / np.sqrt(len(blocks))), 4),
               difference_by_eighth=[round(float(x), 4) for x in (got - B).reshape(8, -1).mean(1)],
               linear_mixture_outside_second_half=round(float((mix.astype(np.float64) - B)[h:].mean()), 4),
               cpu_seconds_part=round(t1 - t0), cpu_seconds_learner=round(time.process_time() - t1))
    print(json.dumps(row))
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    for r in rows:
        r.setdefault("followers_kept", [4, 8, 16])
    rows = [r for r in rows if (r["arm"], r["log2_tokens"], r["followers_kept"]) != (arm, lg, [m3, m2, m1])] + [row]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(
        what="Development: the part that scores a few candidates sign by sign (scripts/dev_candidates_sign_by_sign.py), trained apart in a first pass, read by E78's learner as one more view of its join in a second pass. "
             "Bits per token on the second half of the first n tokens of MiniMind's token stream; difference = learner with the part less E78's frozen tok_svec_reset. Not a registered test.",
        rows=sorted(rows, key=lambda r: (r["arm"], r["log2_tokens"], r["followers_kept"]))), indent=1) + "\n")


def pieces(lg):
    import shutil

    import e77_pair_vectors as e77
    import e90_candidates as e90

    t0 = time.process_time()
    e77.checkpoint = lambda *a: None  # development: no saved state
    work = WORK / f"pieces_{lg}"
    shutil.rmtree(work, ignore_errors=True)
    N = 1 << lg
    e90.run("tok_cand", N, work)
    got = np.load(work / "tok_cand.npy").astype(np.float64)
    said = np.load(work / "tok_cand_said.npz")
    B = np.asarray(np.load(ROOT / "data/e78/tok_svec_reset.npy", mmap_mode="r")[:N], np.float64)
    h = N // 2
    dd = (got - B)[h:]
    blocks = dd.reshape(-1, 1 << 14).mean(1)
    inside = said["among"][h:] == 1
    keep = list(e90.PART["keep"])[::-1]
    row = dict(arm="field_in_pieces", log2_tokens=lg, followers_kept=keep, learner_second_half=round(float(B[h:].mean()), 4), with_the_part_second_half=round(float(got[h:].mean()), 4),
               difference_second_half=round(float(dd.mean()), 4), standard_error=round(float(blocks.std(ddof=1) / np.sqrt(len(blocks))), 4),
               difference_by_eighth=[round(float(x), 4) for x in (got - B).reshape(8, -1).mean(1)],
               sign_among_the_candidates=round(float(inside.mean()), 4), difference_where_among=round(float(dd[inside].mean()), 4), difference_where_not=round(float(dd[~inside].mean()), 4),
               cpu_seconds=round(time.process_time() - t0), peak_gb=json.loads((work / "tok_cand.json").read_text())["peak_gb"])
    print(json.dumps(row))
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    for r in rows:
        r.setdefault("followers_kept", [4, 8, 16])
    rows = [r for r in rows if (r["arm"], r["log2_tokens"], r["followers_kept"]) != (row["arm"], lg, keep)] + [row]
    doc = json.loads(OUT.read_text())
    doc["rows"] = sorted(rows, key=lambda r: (r["arm"], r["log2_tokens"], r["followers_kept"]))
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    if sys.argv[1] == "pieces":
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "scripts"))
        pieces(int(sys.argv[2]))
    else:
        main(sys.argv[1], int(sys.argv[2]), *[int(v) for v in sys.argv[3:6]])
