"""What two past signs say about the next one: a sum of what each says, or something that needs both?

  python3 scripts/measure_interactions_by_distance.py tokens     MiniMind's token stream, 64 kinds of sign
  python3 scripts/measure_interactions_by_distance.py tokens16   the same at 16 kinds
  python3 scripts/measure_interactions_by_distance.py english    WikiText-2, characters (the 63 commonest and one for the rest)
  python3 scripts/measure_interactions_by_distance.py topics     the token stream, 64 kinds by far company (what a sign is about)
  python3 scripts/measure_interactions_by_distance.py slot_topic the nearer sign by near company, the farther and the next by far company
  python3 scripts/measure_interactions_by_distance.py text FILE NAME   the characters of any UTF-8 text file, written as NAME.json

A measurement of the text, not a test of a learner. For two past positions at distances i < j from the sign to
be read, three models of the next kind of sign are fitted on one stretch of text and scored on another:

  each    the next kind given the sign at i alone, and given the sign at j alone
  sum     the best model whose score for a next kind is a term for the sign at i plus a term for the sign at j
          (the model with no three-way term, fitted by iterative proportional fitting); a field of superposed
          images read by a linear unit can say this much of two past signs and no more
          (IlmTheory.Operators.additive_cannot_read_agreement)
  both    the table of the next kind given the two signs together, backed off to the sum where the pair is rare
          (the strength of the back-off is chosen on a third stretch)

`needs_both` = loss(sum) - loss(both), in bits a sign, is what an interaction between the two past signs carries.
A keep for every sign (IlmTheory.Operators.gates_read_interaction) can read it at any distance; a counted view
reads it only inside its window.

Kinds: the first six turns of each sign's path in the tree by likeness that the view mixer builds from the first
6.5 million tokens (ilm.mixer.tree_by_likeness), so a kind holds about one sixty-fourth of the text. Likeness by
near company (the signs that stand next to a sign) gives kinds of place in a sentence; likeness by far company
(the signs 8 to 64 places away) gives kinds of what a sign is about.

Also written: the spectrum of the table of contexts against continuations, one sign each and two signs each (the
canonical correlations, found on one stretch and measured on another, rare contexts damped), which says how many
numbers a state needs at this grain (IlmTheory.Operators.hankel_rank_le).

Writes references/evidence/interactions_by_distance/<name>.json and refuses to overwrite it.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "references/evidence/interactions_by_distance"
DISTANCES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
KAPPAS = [0.25, 1, 4, 16, 64, 256, 1024, 4096, 16384]


def far_vectors(first, n, dim=64, offsets=(8, 12, 16, 24, 32, 48, 64), seed=0):
    """A vector for each sign from the signs that stand 8 to 64 places away: the positive part of the pointwise
    mutual information of the co-occurrence table, reduced to `dim` numbers."""
    C = np.zeros(n * n)
    for d in offsets:
        C += np.bincount(first[:-d] * n + first[d:], minlength=n * n)
    C = C.reshape(n, n)
    C = C + C.T
    r = C.sum(1) + 1e-9
    M = np.maximum(np.log((C + 1e-12) * r.sum() / np.outer(r, r)), 0.0) * (C > 0)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(M @ (M.T @ (M @ rng.standard_normal((n, dim + 16)))))
    U, S, _ = np.linalg.svd(Q.T @ M, full_matrices=False)
    return (Q @ U[:, :dim]) * np.sqrt(S[:dim])


def token_kinds(depth, company="near"):
    from ilm import mixer

    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    n = info["signs"]
    first = np.load(ROOT / "data/minimind/train_tokens.npy").astype(np.int64)
    counts = np.bincount(first, minlength=n)
    tree = mixer.tree_by_likeness(counts, mixer.neighbour_vectors(first, n) if company == "near" else far_vectors(first, n))
    bit, length = tree["bit"], tree["length"]
    code = np.zeros(n, np.int64)
    for d in range(depth):  # a path shorter than `depth` is a kind of its own
        code = code * 2 + np.where(length > d, bit[:, d], 0)
    kinds, kind_of = np.unique(code * 64 + np.minimum(length, depth), return_inverse=True)
    total = (1 << 25) + (1 << 23)
    ids = np.asarray(np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[:total])
    stream = kind_of[ids].astype(np.int64)
    mass = np.bincount(kind_of, weights=counts, minlength=len(kinds))
    return stream, len(kinds), dict(signs=n, kinds=len(kinds), company=company, largest_kind_share=float(mass.max() / mass.sum()),
                                    smallest_kind_share=float(mass.min() / mass.sum()), fit=1 << 25, dev=1 << 22, test=1 << 22)


def english_kinds(path=None):
    if path:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    else:
        import pandas as pd

        text = "\n".join(pd.read_parquet(ROOT / "data/en/raw/train.parquet")["text"].tolist())
    chars, inverse = np.unique(np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32), return_inverse=True)
    counts = np.bincount(inverse)
    order = np.argsort(-counts)
    kind_of = np.full(len(chars), 63, np.int64)
    kind_of[order[:63]] = np.arange(63)
    stream = kind_of[inverse]
    n = len(stream)
    dev = test = n // 10
    return stream, 64, dict(characters=n, distinct=len(chars), kept=63, rest_share=float(counts[order[63:]].sum() / n),
                            fit=n - dev - test, dev=dev, test=test)


def tensor(streams, lo, hi, i, j, K):
    """Counts of (sign at distance i, sign at distance j, next sign) for next-sign positions lo <= t < hi.
    `streams` are the kinds of the nearer sign, of the farther sign and of the next sign; K their numbers."""
    sx, sz, sy = streams
    t0 = max(lo, j)
    y, x, z = sy[t0:hi], sx[t0 - i : hi - i], sz[t0 - j : hi - j]
    return np.bincount((x * K[1] + z) * K[2] + y, minlength=K[0] * K[1] * K[2]).reshape(K).astype(np.float64)


def fit_sum(N, rounds=400, tol=1e-10):
    """The joint model with the three two-way margins of N and no three-way term (iterative proportional fitting).
    Its conditional of the next sign is exp(term(x, y) + term(z, y)), normalised."""
    xy, zy, xz = N.sum(1), N.sum(0), N.sum(2)
    P = np.full_like(N, N.sum() / N.size)
    for r in range(rounds):
        P *= (xy / P.sum(1))[:, None, :]
        P *= (zy / P.sum(0))[None, :, :]
        P *= (xz / P.sum(2))[:, :, None]
        if r % 10 == 9 and np.abs(P.sum(1) - xy).max() < tol * N.sum():
            break
    return P, r + 1


def loss(M, cond):
    """Bits a sign of the conditional model `cond[x, z, y]` on the counts M."""
    return float(-(M * np.log2(cond)).sum() / M.sum())


def pair(streams, parts, i, j, K):
    (f0, f1), (d0, d1), (t0, t1) = parts
    N = tensor(streams, f0, f1, i, j, K) + 0.01  # every cell possible
    D, T = tensor(streams, d0, d1, i, j, K), tensor(streams, t0, t1, i, j, K)
    uni = N.sum((0, 1)) / N.sum()
    px = N.sum(1) / N.sum((1, 2))[:, None]  # next given the sign at i
    pz = N.sum(0) / N.sum((0, 2))[:, None]  # next given the sign at j
    P, rounds = fit_sum(N)
    add = P / P.sum(2, keepdims=True)
    naive = px[:, None, :] * pz[None, :, :] / uni[None, None, :]
    naive /= naive.sum(2, keepdims=True)
    nxz = N.sum(2, keepdims=True)
    full = lambda k: (N + k * add) / (nxz + k)
    dev = [loss(D, full(k)) for k in KAPPAS] + [loss(D, add)]
    best = int(np.argmin(dev))
    both = add if best == len(KAPPAS) else full(KAPPAS[best])
    ones = np.ones(K)
    out = dict(
        i=i, j=j, rounds=rounds, backoff=None if best == len(KAPPAS) else KAPPAS[best],
        none=loss(T, uni[None, None, :] * ones), near=loss(T, px[:, None, :] * ones), far=loss(T, pz[None, :, :] * ones),
        product=loss(T, naive), sum=loss(T, add), both=loss(T, both),
    )
    d = np.log2(both) - np.log2(add)  # per-sign gain of `both` over `sum`, for a standard error
    m = T.sum()
    mean = float((T * d).sum() / m)
    out["needs_both"] = out["sum"] - out["both"]
    out["needs_both_se"] = float(np.sqrt(max((T * (d - mean) ** 2).sum() / m, 0.0) / m))
    out["told_by_both"] = out["none"] - out["both"]
    return out


def spectrum(stream, parts, K, keep=256, floor=64):
    """The table of two-sign contexts against two-sign continuations, without its independent part and scaled by
    the square roots of the margins (its singular values are the canonical correlations). A context or continuation
    met fewer than `floor` times is damped, or a context met once would count as a perfect predictor. Directions are
    found on the fitting stretch; `held_out[k]` is the value of direction k on the test stretch, u_k' Z_test v_k,
    which averages zero for a direction that is noise."""
    def table(lo, hi, width):
        if width == 2:
            a = stream[lo : hi - 3] * K + stream[lo + 1 : hi - 2]
            b = stream[lo + 2 : hi - 1] * K + stream[lo + 3 : hi]
        else:
            a, b = stream[lo : hi - 1], stream[lo + 1 : hi]
        m = K**width
        return np.bincount(a * m + b, minlength=m * m).reshape(m, m).astype(np.float64)

    (f0, f1), _, (t0, t1) = parts
    out = {}
    for width, name in ((1, "one_sign"), (2, "two_signs")):
        C = table(f0, f1, width)
        n = C.sum()
        r, c = C.sum(1) / n, C.sum(0) / n
        W = 1.0 / np.sqrt(np.outer(r + floor / n, c + floor / n))
        U, s, Vt = np.linalg.svd((C / n - np.outer(r, c)) * W, full_matrices=False)
        Ct = table(t0, t1, width)
        nt = Ct.sum()
        Zt = (Ct / nt - np.outer(Ct.sum(1) / nt, Ct.sum(0) / nt)) * W
        k = min(keep, len(s))
        held = np.einsum("ik,ij,kj->k", U[:, :k], Zt, Vt[:k, :])
        energy = np.cumsum(np.maximum(held, 0) ** 2)
        need = lambda share: int(np.searchsorted(energy, share * energy[-1]) + 1)
        out[name] = dict(
            contexts=len(s), fitted=[float(v) for v in s[:k]], held_out=[float(v) for v in held],
            fitted_sum_of_squares=float((s**2).sum()), held_out_sum_of_squares_kept=float(energy[-1]),
            numbers_for_half=need(0.5), numbers_for_90_percent=need(0.9), numbers_for_99_percent=need(0.99),
            held_out_above_0_05=int((held > 0.05).sum()), held_out_above_0_02=int((held > 0.02).sum()), kept=k,
        )
    return out


def main():
    name = sys.argv[1]
    path = None
    if name == "text":  # any UTF-8 text: its 63 commonest characters and one kind for the rest
        path, name = sys.argv[2], sys.argv[3]
    out = OUT / f"{name}.json"
    if out.exists():
        sys.exit(f"{out} exists")
    t = time.time()
    if name == "english" or path:
        stream, k, info = english_kinds(path)
        streams, K = (stream, stream, stream), (k, k, k)
    elif name == "slot_topic":
        near, kn, info = token_kinds(6)
        far, kf, info_far = token_kinds(6, "far")
        info = dict(info, nearer_sign="kinds by near company", farther_and_next_sign="kinds by far company", kinds_far=kf,
                    largest_far_kind_share=info_far["largest_kind_share"])
        streams, K = (near, far, far), (kn, kf, kf)
    else:
        stream, k, info = token_kinds(4 if name == "tokens16" else 6, "far" if name == "topics" else "near")
        streams, K = (stream, stream, stream), (k, k, k)
    fit, dev, test = info["fit"], info["dev"], info["test"]
    parts = ((0, fit), (fit, fit + dev), (fit + dev, fit + dev + test))
    rows = []
    for a, i in enumerate(DISTANCES):
        for j in DISTANCES[a + 1 :]:
            rows.append(pair(streams, parts, i, j, K))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    one = name in ("english", "tokens", "topics") or bool(path)
    result = dict(what=__doc__.split("\n")[0], name=name, text=info, kinds=list(K), distances=DISTANCES, pairs=rows,
                  spectrum=spectrum(streams[0], parts, K[0]) if one else None, seconds=round(time.time() - t))
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print("written", out)


if __name__ == "__main__":
    main()
