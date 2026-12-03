"""What a count pays when it starts from what the shorter context says, measured on the text (a measurement beside
IlmTheory/Parent.lean; not a registered test, nothing is fitted or chosen on it: every strength tried is reported).

scripts/measure_price_of_views.py answers every question of the learner's tree by Laplace's rule from the two counts of
one view's cell, so the first answer at a new context costs one bit. Here the views stand in a chain, as in the
learner: no context, the last sign, the last two, the last three. With a yes and b no counted so far in the cell of a
view, and p the answer of the view before it in the chain (one half before the first),

    answer = (a + s p) / (a + b + s)

for a strength s (Parent.rule; s = 2 with p = 1/2 is Laplace's rule). The text is read once in order and every answer
is given before the cell counts it. Per token, for each strength and each length of chain: the loss in bits. The chain
of length one with s = 2 is the single view `no context` under Laplace's rule; as a check, the last sign, the last two
and the last three under Laplace's rule alone (no chain) are computed the same sequential way and must agree with the
closed form of measure_price_of_views.py.

    python3 -W ignore scripts/measure_price_of_chain.py [largest log2 n, default 24] [output folder]

The result is written after every size; a size already in it is not measured again.
The answers of a question are worked through in parts by the last sign, which changes no count (a cell of the three
longer views never lies in two parts) and keeps the memory at 2^26 tokens near 3 GB.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer_next as mixer  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402

OUT = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "references/evidence/price_of_views")
SIZES = (18, 20, 22, 24, 26)
STRENGTHS = (8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125)
NAMES = ("none", "one", "two", "three")


def before(keys, y):
    """For answers in the order of the text with their cell keys: how many yes and how many no the cell had counted
    before each answer."""
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    n = len(ks)
    new = np.ones(n, bool)
    new[1:] = ks[1:] != ks[:-1]
    del ks
    at = np.arange(n, dtype=np.int32)
    start = np.maximum.accumulate(np.where(new, at, np.int32(0)))
    ys = y[order]
    cy = np.cumsum(ys, dtype=np.int32)
    cy -= ys  # yes before this answer, anywhere
    a_sorted = cy - cy[start]
    b_sorted = at - start - a_sorted
    a, b = np.empty(n, np.int32), np.empty(n, np.int32)
    a[order], b[order] = a_sorted, b_sorted
    return a, b


PARTS = 8  # the answers of a question are worked through in so many parts by the last sign: a cell of the three longer views never lies in two parts (memory)


def main(top=24):
    OUT.mkdir(parents=True, exist_ok=True)
    ids, first, V, _ = e69.stream("tok")
    counts = np.bincount(first, minlength=V)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, V))
    node, bit, length = tree["node"].astype(np.uint64), tree["bit"], tree["length"]
    forks, Vu = np.uint64(tree["nodes"]), np.uint64(V)
    out = OUT / "chain.json"
    rows = json.loads(out.read_text())["rows"] if out.exists() else []
    for lg in [s for s in SIZES if s <= top]:
        if any(r["log2_tokens"] == lg for r in rows):
            continue
        t0 = time.process_time()
        n = 1 << lg
        x = np.asarray(ids[:n]).astype(np.uint64)
        tgt = np.asarray(ids[3:n])
        x1, x2, x3 = x[2 : n - 1], x[1 : n - 2], x[0 : n - 3]
        ctx = [lambda on: x1[on], lambda on: x1[on] * Vu + x2[on], lambda on: (x1[on] * Vu + x2[on]) * Vu + x3[on]]  # built when wanted: memory
        depth = length[tgt]
        chain = np.zeros((len(STRENGTHS), 4))  # bits, by strength and length of chain
        alone = np.zeros(4)  # each view alone under Laplace's rule: the check against the closed form
        answers = 0
        bits_of = lambda p, y: float(-np.log2(np.where(y, p, 1.0 - p)).sum())
        for d in range(int(depth.max())):
            on = depth > d
            if not on.any():
                break
            where = np.flatnonzero(on)
            nodes_all, y_all = node[tgt[where], d], bit[tgt[where], d].astype(bool)
            a0_all, b0_all = before(nodes_all, y_all)  # no context: the cell is the question
            answers += len(where)
            part = (x1[where] % np.uint64(PARTS)).astype(np.int8)
            for k in range(PARTS):
                sel = np.flatnonzero(part == k)
                if not len(sel):
                    continue
                here, nodes, y = where[sel], nodes_all[sel], y_all[sel]
                ab = [(a0_all[sel], b0_all[sel])] + [before(c(here) * forks + nodes, y) for c in ctx]
                for o, (a, b) in enumerate(ab):
                    alone[o] += bits_of((a + 1.0) / (a + b + 2.0), y)  # float64 from the integer counts
                for i, s in enumerate(STRENGTHS):
                    p = np.full(len(sel), 0.5)
                    for o, (a, b) in enumerate(ab):
                        p = (a + s * p) / (a + b + s)
                        chain[i, o] += bits_of(p, y)
                del ab
            del a0_all, b0_all, nodes_all, y_all, part
        T = len(tgt)
        row = dict(log2_tokens=lg, tokens=T, answers=answers, alone_laplace={NAMES[o]: alone[o] / T for o in range(4)},
                   chain={str(s): {NAMES[o]: chain[i, o] / T for o in range(4)} for i, s in enumerate(STRENGTHS)}, cpu_seconds=round(time.process_time() - t0, 1))
        assert abs(row["chain"]["2.0"]["none"] - row["alone_laplace"]["none"]) < 1e-9, row
        rows.append(row)
        print(json.dumps(row), flush=True)
        out.write_text(json.dumps(dict(
            what="The loss of a chain of counted views (no context, the last sign, the last two, the last three) read once in the order of the text, every question of the learner's tree answered by "
                 "(a + s p) / (a + b + s) from the two counts of the view's cell and the answer p of the view before it (one half before the first), on the first n tokens of MiniMind's token stream; "
                 "bits per token, by strength s and by the last view of the chain. alone_laplace: each view alone under Laplace's rule, computed the same sequential way (it equals `counted` of result.json). "
                 "A measurement beside IlmTheory/Parent.lean, not a registered test; every strength tried is reported.",
            signs=int(V), strengths=list(STRENGTHS), rows=rows), indent=1) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
