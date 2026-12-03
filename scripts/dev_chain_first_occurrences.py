"""Development beside scripts/measure_price_of_chain.py (not a registered test; every setting tried is reported).

In that chain every view counts every answer. A shorter view is consulted most where the longer context is new, and
there the right question is not "how often did this answer follow the shorter context" but "in how many different
longer contexts did it follow": a token met a thousand times after one neighbour only is frequent and still unlikely
in a new context (the observation behind Kneser and Ney's smoothing of word counts and behind update exclusion in
prediction by partial matching). Here the chain none <- one <- two <- three is read once in order with exact cells,
every question of the learner's tree answered by (a + s p)/(a + b + s), in three ways:

    all      every view counts every answer (measure_price_of_chain.py)
    first    the last view of the chain counts every answer; a shorter view counts an answer only when the view after
             it in the chain had not counted that answer in its cell before (and, for the views below, so on down)
    both     the shorter views keep both counts and answer with their sum weighted: (a_all*w + a_first) ... not used
             unless asked: see MIX

Bits per token for chains ending at the last two and at the last three, by strength.

    python3 -W ignore scripts/dev_chain_first_occurrences.py [log2 n, default 22]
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

OUT = ROOT / "references/evidence/price_of_views/first_occurrences.json"
STRENGTHS = (4.0, 2.0, 1.0, 0.5)


def cells(keys):
    """The order that sorts the answers by cell (stable: the order of the text inside a cell) and where each cell begins."""
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    n = len(ks)
    new = np.ones(n, bool)
    new[1:] = ks[1:] != ks[:-1]
    start = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    return order, start


def before(order, start, events):
    """How many of these events (a boolean per answer) the cell had counted before each answer."""
    e = events[order].astype(np.int64)
    c = np.cumsum(e) - e
    out = np.empty(len(e), np.int32)
    out[order] = c - c[start]
    return out


def main(lg=22):
    ids, first, V, _ = e69.stream("tok")
    counts = np.bincount(first, minlength=V)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, V))
    node, bit, length = tree["node"].astype(np.uint64), tree["bit"], tree["length"]
    forks, Vu = np.uint64(tree["nodes"]), np.uint64(V)
    t0 = time.process_time()
    n = 1 << lg
    x = np.asarray(ids[:n]).astype(np.uint64)
    tgt = np.asarray(ids[3:n])
    x1, x2, x3 = x[2 : n - 1], x[1 : n - 2], x[0 : n - 3]
    ctx = [lambda on: np.zeros(int(on.sum()), np.uint64), lambda on: x1[on], lambda on: x1[on] * Vu + x2[on], lambda on: (x1[on] * Vu + x2[on]) * Vu + x3[on]]
    depth = length[tgt]
    ways = ("all", "first")
    loss = {end: {w: np.zeros(len(STRENGTHS)) for w in ways} for end in (2, 3)}
    half = len(tgt) // 2  # the second half of the text separately: what remains when the counts are no longer young
    late = {end: {w: np.zeros(len(STRENGTHS)) for w in ways} for end in (2, 3)}
    for d in range(int(depth.max())):
        on = depth > d
        if not on.any():
            break
        where = np.flatnonzero(on)
        nodes, y = node[tgt[on], d], bit[tgt[on], d].astype(bool)
        C = [cells(c(on) * forks + nodes) for c in ctx]
        full = [(before(o, s, y), before(o, s, ~y)) for o, s in C]
        for end in (2, 3):
            # counts of first occurrences, from the view before the last down
            typ = [None] * (end + 1)
            typ[end] = full[end]
            seen = np.where(y, full[end][0], full[end][1]) == 0  # the last view had not counted this answer in its cell
            for k in range(end - 1, -1, -1):
                o, s = C[k]
                typ[k] = (before(o, s, y & seen), before(o, s, ~y & seen))
                seen = seen & (np.where(y, typ[k][0], typ[k][1]) == 0)
            for w, counts_ in (("all", full), ("first", typ)):
                for i, s_ in enumerate(STRENGTHS):
                    p = np.full(len(y), 0.5)
                    for k in range(end + 1):
                        a, b = counts_[k]
                        p = (a + s_ * p) / (a + b + s_)
                    bits = -np.log2(np.where(y, p, 1.0 - p))
                    loss[end][w][i] += float(bits.sum())
                    late[end][w][i] += float(bits[where >= half].sum())
        del C, full
    T = len(tgt)
    name = {2: "ending at the last two", 3: "ending at the last three"}
    row = dict(log2_tokens=lg, tokens=T, strengths=list(STRENGTHS),
               whole={name[e]: {w: [round(v / T, 4) for v in loss[e][w]] for w in ways} for e in (2, 3)},
               second_half={name[e]: {w: [round(v / (T - half), 4) for v in late[e][w]] for w in ways} for e in (2, 3)}, cpu_seconds=round(time.process_time() - t0, 1))
    print(json.dumps(row), flush=True)
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    rows = [r for r in rows if r["log2_tokens"] != lg] + [row]
    OUT.write_text(json.dumps(dict(
        what="A chain of counted views (no context, the last sign, the last two, the last three) read once in order with exact cells, every question of the learner's tree answered by (a + s p)/(a + b + s). "
             "all: every view counts every answer. first: the last view counts every answer and a shorter view counts an answer only when the view after it had not counted that answer in its cell before. "
             "Bits per token over the first n tokens and over their second half, by strength. Development, not a registered test.",
        rows=sorted(rows, key=lambda r: r["log2_tokens"])), indent=1) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 22)
