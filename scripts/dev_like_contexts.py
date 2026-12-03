#!/usr/bin/env python3
"""Development, not a registered test: counted views over contexts that are alike.

The learner counts what followed a context it has met. Where the context is new it falls back to a shorter one, and
there a trained network is far ahead of it (E85's development comparison: five sixths of the learner's gap is at
targets that no earlier pair of the passage gives away). A network treats a context it has not met like the contexts
it resembles. This script gives the counting learner a notion of resemblance without changing how it learns: a sign
far enough back is known not by its identity but by a few bits of where its vector lies (the sign of its inner
product with a few random directions), in several independent ways, and the learner counts on that as on any context.
Two signs with like vectors share most of their cells; a context whose third sign back is new at that place is then
not new to all of the views.

The vectors are the company vectors the learner's code is built from (first 6.5 million tokens), so nothing looks
ahead. The stream is MiniMind's tokens, the learner the counted views of E64 (no field), tables of 2^22 cells.

    nice -n 19 python3 -W ignore scripts/dev_like_contexts.py base 24
    nice -n 19 python3 -W ignore scripts/dev_like_contexts.py f_s23 22   # the same views added to the learner with the
                                                                          # field (E78's arm tok_svec_reset), against its frozen bits
    arms: base; s3 (the third sign back by its bits, the two before the target exact), s2 (the second back, the last
    exact), s23, s234 (and the fourth back with the three nearer exact), h3 and h23 (the same places known by the first
    six turns of the learner's tree, one hard class), i3 (bits of the image of the last three signs together),
    s23w (s23 with eight bits a code), s23m (s23 with eight codes), s23x1 and s23x2 (one code, two codes),
    s1 (the last sign by its bits, nothing exact), s123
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
import e64_view_mixer as e64  # noqa: E402
import e69_passage_superposed as e69  # noqa: E402
import e78_scale_vectors as e78  # noqa: E402

OUT = ROOT / "data/dev/like"
BITS = 22


def codes(ids, vectors, places, bits, seed):
    """For every position the bits of the image of the signs standing at `places` back: one random direction a bit,
    a different block of it for each place (so the image knows which sign stood where)."""
    rng = np.random.default_rng(seed)
    n, d = vectors.shape
    z = np.zeros((len(ids), bits), np.float32)
    for back in places:
        proj = (vectors @ rng.standard_normal((d, bits))).astype(np.float32)  # every sign's inner product with this place's directions
        z[back:] += proj[ids[:-back]]
    code = np.zeros(len(ids), np.int64)
    for b in range(bits):
        code |= (z[:, b] > 0).astype(np.int64) << b
    code[: max(places)] = 0
    return code


def soft(place, exact, codes_n=4, bits=6):
    return [dict(places=(place,), bits=bits, seed=1000 * place + g, back=exact) for g in range(codes_n)]


MIX = [3, 4, 5, 6, 3, 4, 5, 6]  # eight codes of mixed widths: codes 0 to 7
S23 = [(c, 3, (1, 2)) for c in range(8)] + [(c, 2, (1,)) for c in range(8)]


def raw(widths, extra):
    """The sixteen views of k23mix, and more views of several blurred signs. widths: of further groups of eight
    codes (group k has codes 8 + 8k to 15 + 8k); extra: for each further view, ((group, place), ..., exact signs back),
    one such view for each of the eight codes of its groups."""
    views = list(S23)
    for entry in extra:
        pairs, back = entry[:-1], entry[-1]
        views += [tuple((8 + 8 * k + g, d) for k, d in pairs) + (back,) for g in range(8)]
    return dict(bits=MIX + [w for w in widths for _ in range(8)], raw=views)


def company(ids, n, dim=64, reach=2, seed=0):
    """Company vectors that also hold what stood two places before and after (a block of numbers for each place)."""
    from scipy import sparse

    ids = np.asarray(ids)
    uni = np.bincount(ids, minlength=n).astype(np.float64)
    parts = []
    for d in range(1, reach + 1):
        R = np.random.default_rng([seed, d]).standard_normal((n, dim)) / np.sqrt(dim) / np.sqrt(uni + 1.0)[:, None]
        pairs = sparse.coo_matrix((np.ones(len(ids) - d), (ids[d:], ids[:-d])), shape=(n, n)).tocsr()
        parts += [pairs @ R, pairs.T.tocsr() @ R]
    out = np.concatenate(parts, axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def code_vectors(kind, first, n, vectors):
    """The vectors the codes of likeness are cut from. `learned` looks ahead (E74 read the whole stream): a bound only."""
    if kind == "wide":
        return mixer.neighbour_vectors(first, n, dim=256)
    if kind == "two":
        return company(first, n)
    if kind == "learned":
        return np.load(ROOT / "data/e74/state/shape.npz")["fvec"]
    if kind == "random":  # the control: vectors that say nothing about the signs, so that every code is a random partition
        return np.random.default_rng(99).standard_normal((n, vectors.shape[1]))
    return vectors


ARMS = dict(
    base=dict(),
    big=dict(table_bits=23),  # no new view: every table twice the size (what more cells alone give; the sixteen views add half as many cells again)
    big3=dict(table_bits=23, only=(2, 3)),  # twice the size for the tables of the last two and of the last three signs only
    bigk=dict(table_bits=23, like=dict(codes=8, bits=[3, 4, 5, 6, 3, 4, 5, 6], views=[(3, (1, 2)), (2, (1,))])),  # both: every table twice the size, and the sixteen blurred views of k23mix (are the two gains one?)
    bigc=dict(table_bits=23, like=dict(raw([], []), vec="const")),  # the controls of the sixteen views beside tables twice the size: the far sign dropped,
    bigx=dict(table_bits=23, like=dict(raw([], []), vec="exact")),  # kept,
    bigr=dict(table_bits=23, like=dict(raw([], []), vec="random")),  # blurred at random
    s3=dict(aux=soft(3, (1, 2))),
    s2=dict(aux=soft(2, (1,))),
    s23=dict(aux=soft(3, (1, 2)) + soft(2, (1,))),
    s234=dict(aux=soft(3, (1, 2)) + soft(2, (1,)) + soft(4, (1, 2, 3))),
    s23w=dict(aux=soft(3, (1, 2), bits=8) + soft(2, (1,), bits=8)),
    s23m=dict(aux=soft(3, (1, 2), codes_n=8) + soft(2, (1,), codes_n=8)),
    h3=dict(classes=[((1, 0), (2, 0), (3, 6))]),
    h23=dict(classes=[((1, 0), (2, 0), (3, 6)), ((1, 0), (2, 6))]),
    i3=dict(aux=[dict(places=(1, 2, 3), bits=14, seed=7000 + g, back=()) for g in range(4)]),
    s23x1=dict(aux=soft(3, (1, 2), codes_n=1) + soft(2, (1,), codes_n=1)),  # one code a place: a class, cut by hyperplanes
    s23x2=dict(aux=soft(3, (1, 2), codes_n=2) + soft(2, (1,), codes_n=2)),
    k23=dict(like=dict(codes=4, bits=6, views=[(3, (1, 2)), (2, (1,))])),  # s23 by the kernel's own option (no side arrays)
    k23m=dict(like=dict(codes=8, bits=6, views=[(3, (1, 2)), (2, (1,))])),
    k23b5=dict(like=dict(codes=8, bits=5, views=[(3, (1, 2)), (2, (1,))])),
    k23b7=dict(like=dict(codes=8, bits=7, views=[(3, (1, 2)), (2, (1,))])),
    k23b4=dict(like=dict(codes=8, bits=4, views=[(3, (1, 2)), (2, (1,))])),
    k23b3=dict(like=dict(codes=8, bits=3, views=[(3, (1, 2)), (2, (1,))])),
    k23mix=dict(like=dict(codes=8, bits=[3, 4, 5, 6, 3, 4, 5, 6], views=[(3, (1, 2)), (2, (1,))])),
    k23b2=dict(like=dict(codes=8, bits=2, views=[(3, (1, 2)), (2, (1,))])),
    k23c1b3=dict(like=dict(codes=1, bits=3, views=[(3, (1, 2)), (2, (1,))])),  # one partition into eight classes
    k23c2b3=dict(like=dict(codes=2, bits=3, views=[(3, (1, 2)), (2, (1,))])),
    k23c4b3=dict(like=dict(codes=4, bits=3, views=[(3, (1, 2)), (2, (1,))])),  # the cost of s23, coarser
    k23c4b4=dict(like=dict(codes=4, bits=4, views=[(3, (1, 2)), (2, (1,))])),
    k23c16b3=dict(like=dict(codes=16, bits=3, views=[(3, (1, 2)), (2, (1,))])),
    k3b3=dict(like=dict(codes=8, bits=3, views=[(3, (1, 2))])),  # one place only
    k2b3=dict(like=dict(codes=8, bits=3, views=[(2, (1,))])),
    k234b3=dict(like=dict(codes=8, bits=3, views=[(3, (1, 2)), (2, (1,)), (4, (1, 2, 3))])),
    k23sb3=dict(like=dict(codes=8, bits=3, views=[(3, (1, 2)), (2, (1,)), (3, (1,)), (2, ())])),
    kA=dict(like=raw([4, 2], [((0, 2), (1, 3), (1,))])),  # the last sign sharp, the second back at four bits, the third at two
    kB=dict(like=raw([5, 3], [((0, 1), (1, 2), ())])),  # nothing sharp: the last sign at five bits, the second back at three
    kC=dict(like=raw([4, 2], [((0, 3), (1, 4), (1, 2))])),  # two sharp, then four bits, then two
    kD=dict(like=raw([4, 2], [((0, 2), (1, 3), (1,)), ((0, 3), (1, 4), (1, 2))])),
    kwide=dict(like=dict(raw([], []), vec="wide")),  # k23mix with codes cut from other vectors
    ktwo=dict(like=dict(raw([], []), vec="two")),
    klearned=dict(like=dict(raw([], []), vec="learned")),
    krandom=dict(like=dict(raw([], []), vec="random")),  # k23mix with codes that are random partitions of the signs: what coarseness alone gives
    kexact=dict(like=dict(raw([], []), vec="exact")),  # sixteen more tables of the two exact contexts, each hashed its own way: what more cells alone give
    kconst=dict(like=dict(raw([], []), vec="const")),  # sixteen more tables of the two shorter contexts (the blurred sign dropped)
    krandom1=dict(like=dict(codes=1, bits=3, views=[(3, (1, 2)), (2, (1,))], vec="random")),  # one random partition into eight (against k23c1b3)
    k234m=dict(like=dict(codes=8, bits=6, views=[(3, (1, 2)), (2, (1,)), (4, (1, 2, 3))])),
    k23s=dict(like=dict(codes=8, bits=6, views=[(3, (1, 2)), (2, (1,)), (3, (1,)), (2, ())])),  # and with fewer exact signs
    s1=dict(aux=soft(1, ())),  # the last sign itself known only by its bits
    s123=dict(aux=soft(3, (1, 2)) + soft(2, (1,)) + soft(1, ())),
)


def main(name, log2):
    field = name.startswith("f_")  # on top of the learner with the field, against E78's frozen arm
    arm = name[2:] if field else name
    n_tok = 1 << log2
    OUT.mkdir(parents=True, exist_ok=True)
    ids, first, n, line_end = e69.stream("tok")
    ids = ids[:n_tok]
    counts = np.bincount(first, minlength=n)
    vectors = mixer.neighbour_vectors(first, n)
    S = e64.CHINESE
    A = ARMS[arm]
    spec = A.get("aux", [])
    aux = None
    if spec:
        aux = np.zeros((n_tok, len(spec)), np.int64)
        for c, s in enumerate(spec):
            aux[:, c] = codes(ids, vectors, s["places"], s["bits"], s["seed"])
    K = A.get("like")
    like = () if not K else K["raw"] if "raw" in K else [(c, d, back) for d, back in K["views"] for c in range(K["codes"])]
    table = mixer.views(**dict(S["views"], classes=A.get("classes", ()), aux=[((c,), 0, s["back"]) for c, s in enumerate(spec)], like=like))
    extra = dict(e78.FIELDS["tok_svec_reset"], field_vectors=mixer.neighbour_vectors(first, n, dim=e78.DIM)) if field else {}
    if K:
        cv = code_vectors(K.get("vec"), first, n, vectors)
        extra["like"] = mixer.like_codes(cv, len(K["bits"]), K["bits"]) if "raw" in K else mixer.like_codes(cv, K["codes"], K["bits"])
        if K.get("vec") == "exact":  # the control for more tables alone: every code is the sign itself, nothing is pooled
            extra["like"] = np.tile(np.arange(n, dtype=np.int32), (len(extra["like"]), 1))
        if K.get("vec") == "const":  # the other end: every sign has the same code, so the views are sixteen more copies of the two shorter contexts
            extra["like"] = np.zeros_like(extra["like"])
    more = {}
    if "table_bits" in A:  # larger tables, for all views or for the views of the given orders alone
        orders = list(S["views"].get("orders", (1, 2, 3, 4, 5)))
        grow = [A["table_bits"] - BITS if ("only" not in A or (v < len(orders) and orders[v] in A["only"])) else 0 for v in range(int(table["offs"].shape[0]))]
        more = dict(more_bits=grow)
    m = mixer.Mixer(mixer.tree_by_likeness(counts, vectors), table, content=mixer.content_signs(counts), page_sign=line_end, **dict(S["model"], bits=e78.BITS if field else BITS), **extra, **more)
    got = np.zeros(n_tok, np.float32)
    step = min(1 << 20, n_tok)
    t0 = time.process_time()
    for a in range(0, n_tok, step):
        got[a : a + step] = m.read(ids, a, a + step, aux=aux)
        print(json.dumps(dict(arm=name, signs=a + step, bits=round(float(got[a : a + step].mean()), 4), cpu=round(time.process_time() - t0))), flush=True)
    np.save(OUT / f"{name}_{log2}.npy", got)
    res = dict(arm=name, tokens=n_tok, views=int(table["offs"].shape[0]), bits_all=round(float(got.mean()), 4), bits_second_half=round(float(got[n_tok // 2 :].mean()), 4), cpu_seconds=round(time.process_time() - t0))
    base = None
    if field:
        base = np.asarray(np.load(ROOT / "data/e78/tok_svec_reset.npy", mmap_mode="r")[:n_tok], np.float64)
    elif arm != "base" and (OUT / f"base_{log2}.npy").exists():
        base = np.load(OUT / f"base_{log2}.npy").astype(np.float64)
    if base is not None:
        d = (got.astype(np.float64) - base)[n_tok // 2 :]
        blocks = d.reshape(-1, 1 << 14).mean(1)
        res.update(minus_base_second_half=round(float(d.mean()), 4), se=round(float(blocks.std(ddof=1) / np.sqrt(len(blocks))), 4), largest=round(float(np.abs(d).max()), 5))
    print(json.dumps(res), flush=True)
    with open(OUT / "log.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24)
