"""What a counted view pays for its contexts, measured on the text (a measurement beside IlmTheory/Price.lean; not a
registered test, nothing is fitted or chosen on it).

For the first n tokens of MiniMind's token stream and views of the history (the last sign; the last sign and three
or six bits of the one before; the last two; the last two and three or six bits of the third; the last three; and, as
a control, the same bits cut from vectors that say nothing about the signs, which are random partitions), every
question of the learner's tree is answered by Laplace's rule from the two counts of its cell (context, fork), read once
in the order of the text. Per token and view:

    counted     the loss of that count, exactly: sum over cells of log2((k+m+1)! / (k! m!))
    hindsight   the loss of the best fixed rate of every cell, known afterwards: the least any rates of that view give
    price       counted - hindsight: between 0 and the sum of log2(n_c + 1) (Price.price_of_a_count, counted_le_best_rate)
    bound       sum over cells of log2(n_c + 1), and C log2(1 + N / C) for C cells and N answers (Price.price_le_of_cells)

    python3 -W ignore scripts/measure_price_of_views.py [largest log2 n, default 26] [output folder]

The result is written after every size, and a view already in it at a size is not measured again.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ilm import mixer_next as mixer  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402

OUT = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "references/evidence/price_of_views")
SIZES = (18, 20, 22, 24, 26)
LN2 = np.log(2.0)


def cells(keys, bits):
    """For answers with their cell keys: the number of yes and of no in every cell. The keys are sorted in place."""
    keys *= np.uint64(2)
    keys += bits.astype(np.uint64)
    keys.sort()
    start = np.concatenate([[0], np.flatnonzero(keys[1:] != keys[:-1]) + 1])
    cnt = np.diff(np.concatenate([start, [len(keys)]]))
    u = keys[start]
    cell, yes = u >> np.uint64(1), (u & np.uint64(1)).astype(bool)
    first = np.ones(len(u), bool)
    first[1:] = cell[1:] != cell[:-1]
    idx = np.cumsum(first) - 1
    k = np.bincount(idx, weights=np.where(yes, cnt, 0), minlength=idx[-1] + 1)
    m = np.bincount(idx, weights=np.where(yes, 0, cnt), minlength=idx[-1] + 1)
    return k, m


def xlog2(a, n):
    out = np.zeros_like(a)
    pos = a > 0
    out[pos] = a[pos] * np.log2(a[pos] / n[pos])
    return out


def main(top=26):
    OUT.mkdir(parents=True, exist_ok=True)
    ids, first, V, _ = e69.stream("tok")
    counts = np.bincount(first, minlength=V)
    vectors = mixer.neighbour_vectors(first, V)
    tree = mixer.tree_by_likeness(counts, vectors)
    node, bit, length = tree["node"].astype(np.uint64), tree["bit"], tree["length"]
    forks = np.uint64(tree["nodes"])
    codes = mixer.like_codes(vectors, 8, [3, 4, 5, 6, 3, 4, 5, 6]).astype(np.uint64)  # the codes of E89
    c3, c6 = codes[0], codes[3]
    blind = mixer.like_codes(np.random.default_rng(99).standard_normal(vectors.shape), 8, [3, 4, 5, 6, 3, 4, 5, 6]).astype(np.uint64)
    r3, r6 = blind[0], blind[3]  # the control: codes cut from vectors that say nothing about the signs (random partitions)
    Vu = np.uint64(V)
    out = OUT / "result.json"
    rows = json.loads(out.read_text())["rows"] if out.exists() else []  # sizes already measured are kept
    for lg in [s for s in SIZES if s <= top]:
        have = {r["view"] for r in rows if r["log2_tokens"] == lg}
        n = 1 << lg
        x = np.asarray(ids[:n]).astype(np.uint64)
        tgt = np.asarray(ids[3:n])
        x1, x2, x3 = x[2 : n - 1], x[1 : n - 2], x[0 : n - 3]
        views = dict(one=lambda: x1.copy(), one_and_3_bits=lambda: x1 * np.uint64(8) + c3[x2], one_and_6_bits=lambda: x1 * np.uint64(64) + c6[x2], two=lambda: x1 * Vu + x2,
                     two_and_3_bits=lambda: (x1 * Vu + x2) * np.uint64(8) + c3[x3], two_and_6_bits=lambda: (x1 * Vu + x2) * np.uint64(64) + c6[x3], three=lambda: (x1 * Vu + x2) * Vu + x3,
                     one_and_3_random_bits=lambda: x1 * np.uint64(8) + r3[x2], one_and_6_random_bits=lambda: x1 * np.uint64(64) + r6[x2],
                     two_and_3_random_bits=lambda: (x1 * Vu + x2) * np.uint64(8) + r3[x3], two_and_6_random_bits=lambda: (x1 * Vu + x2) * np.uint64(64) + r6[x3])
        depth = length[tgt]
        for name, make in views.items():  # one view in memory at a time
            if name in have:
                continue
            t0 = time.process_time()
            ctx = make()
            C = N = 0
            counted = hindsight = bound = 0.0
            for d in range(int(depth.max())):
                on = depth > d
                if not on.any():
                    break
                k, m = cells(ctx[on] * forks + node[tgt[on], d], bit[tgt[on], d])
                tot = k + m
                counted += float((gammaln(tot + 2) - gammaln(k + 1) - gammaln(m + 1)).sum()) / LN2
                hindsight += float(-(xlog2(k, tot) + xlog2(m, tot)).sum())
                bound += float(np.log2(tot + 1).sum())
                C += len(k)
                N += int(tot.sum())
            del ctx
            T = len(tgt)
            row = dict(view=name, log2_tokens=lg, tokens=T, answers=N, cells=C, counted=counted / T, hindsight=hindsight / T, price=(counted - hindsight) / T, bound_by_cells=bound / T,
                       bound_by_number_of_cells=C * np.log2(1 + N / C) / T, cpu_seconds=round(time.process_time() - t0, 1))
            assert -1e-6 <= row["price"] <= row["bound_by_cells"] + 1e-6 <= row["bound_by_number_of_cells"] + 2e-6, row
            rows.append(row)
            print(json.dumps(row), flush=True)
        out.write_text(json.dumps(dict(
            what="The loss of single counted views of the history read once by Laplace's rule, question by question of the learner's tree, on the first n tokens of MiniMind's token stream; "
                 "bits per token. counted = hindsight + price. A measurement beside IlmTheory/Price.lean, not a registered test.",
            signs=int(V), rows=rows), indent=1) + "\n")  # written after every size: the machine restarts without notice


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 26)
