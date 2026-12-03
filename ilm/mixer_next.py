"""Many counted views of the context, mixed by units that learn while they read.

Every sign has a code: its path through a binary tree over the signs (`tree_by_frequency`,
`tree_by_likeness`). Predicting a sign is answering the yes/no questions on its path.
A view is one way of looking at the history (the last k signs, signs with some skipped,
the word so far, coarse classes of earlier signs read off the same tree, the longest
stretch met before, and where the sentence stands: how long since a sign of a class the
learner chose to keep track of, and what followed it; see `ilm/structure.py`). For each question, each view keeps two small counts for its
context. What a pair of counts is worth is itself learned (a table per view), and the
views are joined in the exponent by units whose weights are picked by a small context
and moved one small step after every answer. Nothing is fitted beforehand and nothing is
propagated backward: one pass, each unit with its own convex problem.

    m = Mixer(tree, views(...))
    bits = m.read(ids)                # bits for every position, learning as it goes
    more = m.write(ids, 200)          # the signs it would write next
    m.save(folder); m = Mixer.load(folder)

From the command line, with characters as signs:

    python3 -m ilm.mixer learn TEXT --out DIR [--script chinese|english] [--bits 22] [--structure]
    python3 -m ilm.mixer score DIR TEXT [--frozen]
    python3 -m ilm.mixer write DIR "how it begins" [-n 200] [--temperature 0.8]

This file is the library's next kernel in development (ilm/mixer.py is bound by a running registered test and is not
changed): everything of ilm/mixer.py, bit for bit when the new options are off, and one more reading of the field.
field_topics=K: K topics; before every sign their shares are a softmax of K linear readings of the field (the same field
the linear units read); each topic has a term of its own for every question, on top of the field's linear reading; the
estimate given to the units is the topics' estimates mixed with the shares, and along the questions of one sign the
shares are updated by the answers already given (the exact mixture). After the sign every topic's terms step by the
share the topic had in the end, and the shares' reading steps toward those final shares (the gradient of the mixture's
likelihood). IlmTheory.Bag.mixture_predictive_field: for a source that is a mixture of topics this form is exact.

field_hidden=H: H units between the field and the questions. Before every sign each takes the tanh of a linear reading
of the field; every question reads the H values linearly, on top of the field's own linear reading. After the sign the
questions' readings have stepped by their errors, and each hidden unit's reading of the field steps by what the
questions wanted of it (one step of the gradient through one layer; nothing is carried back through earlier signs,
because the field itself is a fixed sum). With field_learn the signs' vectors learn from the hidden units too.
"""

import heapq
import json
from pathlib import Path

import numpy as np
from numba import njit

MAXD = 56


def _paths(n, parent, side, root):
    """For every leaf: the internal nodes on its path from the root (numbered from 0) and the turns taken."""
    node = np.zeros((n, MAXD), np.int32)
    bit = np.zeros((n, MAXD), np.int8)
    length = np.zeros(n, np.int32)
    for s in range(n):
        path, x = [], s
        while x != root:
            path.append((parent[x] - n, side[x]))
            x = parent[x]
        path.reverse()
        if len(path) > MAXD:
            raise ValueError("code deeper than MAXD")
        length[s] = len(path)
        for d, (j, b) in enumerate(path):
            node[s, d], bit[s, d] = j, b
    child = np.zeros((max(n - 1, 1), 2), np.int64)  # for a fork and an answer: the next fork, or -(sign + 1) at the end of a path
    for x in range(2 * n - 1):
        if x != root:
            child[parent[x] - n, side[x]] = (x - n) if x >= n else -(x + 1)
    return dict(node=node, bit=bit, length=length, nodes=n - 1, child=child, root=int(root - n))


def tree_by_frequency(counts):
    """Huffman's tree: frequent signs have short paths; which signs share a branch means nothing."""
    n = len(counts)
    heap = [(float(c) + 0.5, i) for i, c in enumerate(counts)]
    heapq.heapify(heap)
    parent, side, nxt = np.zeros(2 * n - 1, np.int64), np.zeros(2 * n - 1, np.int8), n
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        parent[a[1]], side[a[1]], parent[b[1]], side[b[1]] = nxt, 0, nxt, 1
        heapq.heappush(heap, (a[0] + b[0], nxt))
        nxt += 1
    return _paths(n, parent, side, nxt - 1)


def tree_by_likeness(counts, vectors):
    """A tree in which signs that are alike share a branch, and frequent signs still have short paths:
    each group is laid along its main direction of difference and cut where the mass halves."""
    n = len(counts)
    mass = np.asarray(counts, np.float64) + 0.5
    X = np.asarray(vectors, np.float64)
    parent, side = np.zeros(2 * n - 1, np.int64), np.zeros(2 * n - 1, np.int8)
    nxt = [n]

    def split(members):
        if len(members) == 1:
            return int(members[0])
        me = nxt[0]
        nxt[0] += 1
        if len(members) == 2:
            order = np.arange(2)
        else:
            w = mass[members]
            Z = X[members] - (X[members] * w[:, None]).sum(0) / w.sum()
            v = Z[int(np.argmax((Z * Z).sum(1) * w))].copy()  # the main direction, by repeated multiplication
            for _ in range(12):
                v = Z.T @ (w * (Z @ v))
                v /= max(float(np.linalg.norm(v)), 1e-30)
            order = np.argsort(Z @ v, kind="stable")
        m = members[order]
        c = np.cumsum(mass[m])
        k = int(np.searchsorted(c, c[-1] / 2))
        k = min(max(k, 0), len(m) - 2)
        if k > 0 and abs(c[k - 1] - c[-1] / 2) < abs(c[k] - c[-1] / 2):
            k -= 1
        for part, b in ((m[: k + 1], 0), (m[k + 1 :], 1)):
            child = split(part)
            parent[child], side[child] = me, b
        return me

    import sys

    sys.setrecursionlimit(100000)
    root = split(np.arange(n))
    return _paths(n, parent, side, root)


def neighbour_vectors(ids, n, dim=64, seed=0):
    """What stands before and after each sign, counted once and folded to `dim` numbers a side."""
    from scipy import sparse

    ids = np.asarray(ids)
    R = np.random.default_rng(seed).standard_normal((n, dim)) / np.sqrt(dim)
    uni = np.bincount(ids, minlength=n).astype(np.float64)
    R = R / np.sqrt(uni + 1.0)[:, None]  # frequent neighbours count for less
    pairs = sparse.coo_matrix((np.ones(len(ids) - 1), (ids[1:], ids[:-1])), shape=(n, n)).tocsr()  # row: a sign; column: what stood before it
    out = np.concatenate([pairs @ R, pairs.T.tocsr() @ R], axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def like_codes(vectors, codes=4, bits=6, seed=0):
    """For every sign, `codes` independent codes of `bits` bits: on which side of so many random hyperplanes its vector
    lies. Two signs whose vectors stand at an angle a share one code with chance (1 - a/pi)^bits."""
    vectors = np.asarray(vectors, np.float64)
    out = np.zeros((codes, len(vectors)), np.int32)
    for c in range(codes):
        b = bits if np.isscalar(bits) else bits[c]  # a width for each code, if a list is given
        side = vectors @ np.random.default_rng([seed, c]).standard_normal((vectors.shape[1], b)) > 0
        out[c] = side @ (1 << np.arange(b))
    return out


def views(orders=(1, 2, 3, 4, 5), skips=(), classes=(), words=(), recent=0, recent_with_last=0, recent_words=0, recent_words_with_word=0, page=(), stretch=(), since=0, after=0, aux=(), opening=(), meaning=(), like=(), width=12):
    """The table of views. orders: the last k signs (a chain, each refining the one before).
    skips: tuples of distances back, e.g. (2,), (2, 3), (1, 3). classes: tuples of (distance, depth):
    the sign that far back, known only to `depth` questions of its code. words: 1 the word so far,
    2 with the word before, 3 with the two before. recent: so many of the content signs last met on
    the page, one view each; recent_with_last: the first so many of them again, each together with the
    last sign. recent_words, recent_words_with_word: the same for the long words last met, alone and
    together with the word so far. page: views that count within the passage being read, each (words, signs back):
    (0, ()) what stands in this passage, (0, (1,)) what followed the last sign in this passage, (1, ()) the words of
    this passage that begin like the word so far. stretch: the same views counted within a longer stretch of
    text (a fixed number of signs). since, after: so many classes of signs that the model keeps track of (given to
    `Mixer` as `trackers`, from `ilm.structure.find_trackers`): for a `since` class the signs since its last member
    (alone, with the last sign) and which member it was (with the count); for an `after` class the sign that
    followed its last member (with the last sign). aux: (columns of the caller's own marks, words, signs back).
    opening: views of how the passage began, each (which of its first two signs, signs back), e.g. ((0,), (1,)): the first
    sign of the passage together with the last sign. meaning: views of the class of the passage's meaning (given to `Mixer`
    as `meaning_vectors`), each the signs back to join it with, e.g. () or (1,). like: views in which one sign is known
    only by a few bits of where its vector lies (given to `Mixer` as `like`, from `like_codes`), each (which code, how
    far back that sign stands, the signs back that are known exactly), e.g. (0, 3, (1, 2)): signs with like vectors
    share most of their cells, so a context that is new in its third sign back is not new to every such view. Several
    signs of one view may be known so: ((code, place), (code, place), ..., exact signs back), at most four."""
    rows = [(tuple((d, 0) for d in range(1, k + 1)), 0, 1, ()) for k in orders]
    rows += [(tuple((d, 0) for d in s), 0, 0, ()) for s in skips]
    rows += [(tuple(c), 0, 0, ()) for c in classes]
    rows += [((), w, 0, ()) for w in words]
    rows += [((), 0, 0, (-(k + 1),)) for k in range(recent)]
    rows += [(((1, 0),), 0, 0, (-(k + 1),)) for k in range(recent_with_last)]
    rows += [((), 0, 0, (-(100 + k + 1),)) for k in range(recent_words)]
    rows += [((), 1, 0, (-(100 + k + 1),)) for k in range(recent_words_with_word)]
    rows += [(tuple((d, 0) for d in back), w, 0, (-200,)) for w, back in page]
    rows += [(tuple((d, 0) for d in back), w, 0, (-201,)) for w, back in stretch]
    rows += [(tuple((d, 0) for d in back), 0, 0, tuple(-202 - c for c in cols)) for cols, back in opening]
    rows += [(tuple((d, 0) for d in back), 0, 0, (-204,)) for back in meaning]
    for k in range(since):  # marks of class k: -(300 + 3k) its count, -(301 + 3k) which member, -(302 + 3k) what followed
        rows += [((), 0, 0, (-(300 + 3 * k),)), (((1, 0),), 0, 0, (-(300 + 3 * k),)), ((), 0, 0, (-(300 + 3 * k), -(301 + 3 * k)))]
    rows += [(((1, 0),), 0, 0, (-(302 + 3 * (since + k)),)) for k in range(after)]
    rows += [(tuple((d, 0) for d in back), w, 0, tuple(c + 1 for c in cols)) for cols, w, back in aux]
    for entry in like:  # (code, place, back), or ((code, place), (code, place), ..., back) for several blurred signs (at most four)
        pairs, back = ([entry[:2]], entry[2]) if np.isscalar(entry[0]) else (entry[:-1], entry[-1])
        rows.append((tuple((d, 0) for d in back), 0, 0, tuple(-(100000 + 64 * c + d) for c, d in pairs)))  # d < 64
    V = len(rows)
    offs, pref, auxc = np.zeros((V, width), np.int32), np.zeros((V, width), np.int32), np.zeros((V, 4), np.int32)
    wordk, chain = np.zeros(V, np.int32), np.zeros(V, np.int32)
    for v, (ctx, w, ch, cols) in enumerate(rows):
        for i, (d, p) in enumerate(ctx):
            offs[v, i], pref[v, i] = d, p
        for i, c in enumerate(cols):
            auxc[v, i] = c
        wordk[v], chain[v] = w, ch
    return dict(offs=offs, pref=pref, wordk=wordk, chain=chain, auxc=auxc)


@njit(cache=True)
def _st(p):
    return np.log(p / (1.0 - p))


@njit(cache=True)
def _sq(z):
    if z > 30.0:
        z = 30.0
    if z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + np.exp(-z))


@njit(cache=True)
def _clip(z, lim):
    if z > lim:
        return lim
    if z < -lim:
        return -lim
    return z


MB, RB = 12, 33  # buckets of match length; steps of the final refinement


LEAF = np.uint32(0x80000000)  # a cell that keeps one follower: the sign in bits 8 to 23, how often in bits 24 to 30


@njit(cache=True)
def _slot(cell, first, hvv, j, vb):
    """Where the cell of a view's context and a question stands (or would be put), its check byte, and whether it is there.
    For the views that keep an unbranched tail in one cell (`compact`)."""
    h = (hvv ^ np.uint64(j + 1)) * np.uint64(0x165667B19E3779F9)
    h ^= h >> np.uint64(32)
    i = first + np.int64(h >> np.uint64(64 - vb))
    ck = np.uint32((h & np.uint64(255)) | np.uint64(1))
    e = cell[i]
    if (e & np.uint32(255)) != ck:
        i2 = i ^ 1
        e2 = cell[i2]
        if (e2 & np.uint32(255)) == ck:
            i, e = i2, e2
        else:  # neither is this one: the cell that has counted less gives way
            n1 = ((e >> np.uint32(24)) & np.uint32(127)) if (e & LEAF) != 0 else (((e >> np.uint32(8)) & np.uint32(255)) + ((e >> np.uint32(16)) & np.uint32(255)))
            n2 = ((e2 >> np.uint32(24)) & np.uint32(127)) if (e2 & LEAF) != 0 else (((e2 >> np.uint32(8)) & np.uint32(255)) + ((e2 >> np.uint32(16)) & np.uint32(255)))
            if n2 < n1:
                i, e = i2, e2
    return i, ck, (e & np.uint32(255)) == ck


@njit(cache=True)
def _count(cell, i, ck, y, L, fold):
    """One more answer y in a cell that counts both answers: the same rule as in `_run`."""
    e = cell[i]
    a0, a1 = np.int64((e >> np.uint32(8)) & np.uint32(255)), np.int64((e >> np.uint32(16)) & np.uint32(255))
    if y == 1:
        if a1 < L:
            a1 += 1
        if a0 > 2:
            if fold == 1:
                a0 = a0 // 2 + 1
            elif fold == 2:
                a0 = a0 - (a0 + 3) // 4
            elif fold == 3:
                a0 = 2
    else:
        if a0 < L:
            a0 += 1
        if a1 > 2:
            if fold == 1:
                a1 = a1 // 2 + 1
            elif fold == 2:
                a1 = a1 - (a1 + 3) // 4
            elif fold == 3:
                a1 = 2
    cell[i] = ck | (np.uint32(a0) << np.uint32(8)) | (np.uint32(a1) << np.uint32(16))


@njit(cache=True)
def _run(ids, begin, end, write_from, rnd, temperature, aux, node, bit, length, nodes, child, root, offs, pref, wordk, chain, auxc, vbits, start, anchor, letter, content,
         par, cell, w_prev, w_own, base, base_n, match_worth, Wa, Wb, Wc, U, Ra, Rb, mtab, si, su, cur, curw, tracked, last_member, runs, rtab, rworth, trie, bcell, wb_prev, wb_own, curp, bfam, fcell, wf_prev, wf_own, wcell, ww_prev, ww_own, mvecs, mplanes, mvec, mstate, fvec, fdec, fstate, fw, fkind, fgw, fwm, fgh, fpv, ftv, fwv, fgh2, fvs, aq, ak, ab, tg, tb, ta, hidw, hidb, hidv, like, learn):
    V = offs.shape[0]
    L, fold, match_min, refine, gap, word_min = par[0], par[1], par[2], par[3], par[4], par[5]
    lr_mix, lr_unit = par[6] * 1e-6, par[7] * 1e-6
    page_sign, page_len, page, stretch_len = par[8], par[9], si[3], par[10]
    pstart = si[4]  # where the passage being read began
    BLD = par[18]  # if > 0, each content sign's evidence is also kept by the class of the last sign, to this depth of the code
    MB_ = par[17]  # hyperplanes that cut the passage's meaning vector into classes (0: none)
    R = runs.shape[0]  # memories of what followed the last k signs: one cell a context
    rbits = par[11]
    B, bbits, bscope = par[12], par[13], par[14]  # the content signs of the passage, superposed: so many of them, the cells of their table, and 1 if only those of this passage count
    FAM = 1 if (B > 0 and par[15] == 1) else 0  # each content sign also speaks for its family (bfam), in a table of its own
    WB = par[16]  # the long words last met, superposed in the same way (for scripts that write words)
    FLD = 1 if fdec.shape[0] > 0 and fvec.shape[0] > 1 else 0  # a decaying field of the signs' vectors, read at every question by a learned linear unit
    FS, FD = fdec.shape[0], fvec.shape[1]
    AH = aq.shape[0] if (FLD == 1 and aq.shape[1] > 1) else 0  # heads of attention: the last sign chooses which of the signs before it speak
    AW, AK = ab.shape[1], aq.shape[2]
    FX = (FS + AH) * FD
    fx = np.zeros(FX)
    flr = par[20] * 1e-6
    FL = par[21] if FLD == 1 else 0  # the vectors of the last FL signs learn too: one step down the readouts' loss, by the share each has in the field
    vlr = par[22] * 1e-6
    FR = par[23] if FLD == 1 else 0  # 1: the field starts afresh after each passage-ending sign
    gx = np.zeros(FX)  # what the readouts would have wanted of the field, summed over the questions of the path
    finv = np.zeros(max(FS, 1))
    alr = par[24] * 1e-6
    ASK, AKL = par[25], par[26]  # 1: the last sign asks and only the signs before it answer; 1: the keys learn as well as the queries
    aal, aat, ainv, ana = np.zeros((max(AH, 1), max(AW, 1))), np.zeros((max(AH, 1), FD)), np.zeros(max(AH, 1)), 0
    FG = 1 if (FLD == 1 and fgw.shape[0] > 1) else 0  # a second readout of the field for each kind of last sign
    NG = fgw.shape[0] // max(fw.shape[0], 1) if FG == 1 else 1
    FM = 1 if (FLD == 1 and fgh.shape[0] > 1) else 0  # a third readout of the field, its weights scaled by a gain vector of the last sign
    FP = 1 if (FLD == 1 and fpv.shape[0] > 1) else 0  # pairs of signs have meaning vectors of their own, kept in a hashed table
    pmask = np.uint64(fpv.shape[0] - 1)
    FT = 1 if (FLD == 1 and ftv.shape[0] > 1) else 0  # and runs of three signs, in a table of their own
    tmask = np.uint64(ftv.shape[0] - 1)
    FWD = 1 if (FLD == 1 and fwv.shape[0] > 1) else 0  # and every finished word (a run of letters), hashed, in a table of its own
    wmask = np.uint64(fwv.shape[0] - 1)
    lsg = 0
    FM2 = 1 if (FM == 1 and fgh2.shape[0] > 1) else 0  # the gains of the sign before the last multiply the last sign's
    lsg2 = 0
    FSV = 1 if (FLD == 1 and fvs.shape[0] > 1) else 0  # every sign has a vector of its own for each time scale
    gk = 0
    TK = tg.shape[0] if (FLD == 1 and tg.shape[1] > 1) else 0  # topics: shares that are a softmax of linear readings of the field; each topic has a term of its own for every question
    TOP = 1 if TK > 0 else 0
    tlr, tglr, TGX = par[27] * 1e-6, par[28] * 1e-6, par[29]
    HH = hidw.shape[0] if (FLD == 1 and hidw.shape[1] > 1) else 0  # hidden units between the field and the questions
    hlr, hwlr = par[30] * 1e-6, par[31] * 1e-6
    hh, hgr = np.zeros(max(HH, 1)), np.zeros(max(HH, 1))
    tw, tw0 = np.zeros(max(TK, 1)), np.zeros(max(TK, 1))
    tpn, tpy, tpp, tnp = np.zeros(bit.shape[1] + 1, np.int64), np.zeros(bit.shape[1] + 1), np.zeros((bit.shape[1] + 1, max(TK, 1))), 0
    NI = V + 3 + R + (4 if B > 0 else 0) + 4 * FAM + (4 if WB > 0 else 0) + FLD + TOP  # views, the bare question, the match, a constant, the memories of what followed, the passage's signs superposed
    bsl, bst, bth = np.zeros(max(B, 1), np.int64), np.zeros(max(B, 1), np.int64), np.zeros(max(B, 1), np.uint8)
    bkk = np.zeros(max(B, 1), np.uint32)
    fsl, fst, fth = np.zeros(max(B, 1), np.int64), np.zeros(max(B, 1), np.int64), np.zeros(max(B, 1), np.uint8)
    fkk = np.zeros(max(B, 1), np.uint32)
    fz = np.zeros(max(B, 1))
    wsl, wst, wth = np.zeros(max(WB, 1), np.int64), np.zeros(max(WB, 1), np.int64), np.zeros(max(WB, 1), np.uint8)
    wkk = np.zeros(max(WB, 1), np.uint32)
    wz = np.zeros(max(WB, 1))
    bz = np.zeros(max(B, 1))
    rp, rc, ri = np.zeros(R, np.int64), np.zeros(R, np.int64), np.zeros(R, np.int64)
    rk = np.zeros(R, np.uint32)
    ralive = np.zeros(R, np.uint8)
    # for a view that keeps an unbranched tail in one cell: vm 0 cells are looked up; 1 inside a kept follower (lf, lc, at cell ls
    # with check lck, from depth ld); 3 the first question without a cell (the follower will be kept there); 2 below it; 4 nothing to write
    vm, lf, lc, ls, ld, pi = np.zeros(V, np.int64), np.zeros(V, np.int64), np.zeros(V, np.int64), np.zeros(V, np.int64), np.zeros(V, np.int64), np.zeros(V, np.int64)
    lck, pk, tk = np.zeros(V, np.uint32), np.zeros(V, np.uint32), np.zeros(V, np.uint32)
    bits = np.zeros(end - begin, np.float32)
    x = np.zeros(NI)
    slot = np.zeros(V, np.int64)
    state = np.zeros(V, np.int64)
    fresh = np.zeros(V, np.uint8)
    hv = np.zeros(V, np.uint64)
    pv = np.zeros(V)
    sv = np.zeros(V)
    K1, K2, K3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F), np.uint64(0x165667B19E3779F9)
    mptr, mlen = si[0], si[1]
    wh, pw1, pw2, wl = su[0], su[1], su[2], si[2]
    for t in range(begin, end):
        given = t < write_from
        if page_sign >= 0:  # which passage this is: a new one after every passage-ending sign, or every `page_len` signs
            if t > 0 and ids[t - 1] == page_sign:
                page += 1
                pstart = t
                if MB_ > 0:
                    for i in range(mvec.shape[0]):
                        mvec[i] = 0.0
                    mstate[0] = 0
        else:
            page = t // page_len
            pstart = page * page_len
            if MB_ > 0 and mstate[1] != page:
                for i in range(mvec.shape[0]):
                    mvec[i] = 0.0
                mstate[0], mstate[1] = 0, page
        u = t - gap  # the content signs met on the page, most recent first
        if u >= 0 and cur.shape[0] > 0 and content[ids[u]] > 0:
            m = ids[u] + 1
            k = cur.shape[0] - 1
            for i in range(cur.shape[0]):
                if cur[i] == m:
                    k = i
                    break
            for i in range(k, 0, -1):
                cur[i] = cur[i - 1]
                curp[i] = curp[i - 1]
            cur[0] = m
            curp[0] = page
        for v in range(V):  # the context of every view
            h = np.uint64(v + 1) * K1
            for i in range(offs.shape[1]):
                o = offs[v, i]
                if o == 0:
                    break
                q = 0
                if t - o >= 0:
                    c = ids[t - o]
                    p = pref[v, i]
                    q = (nodes + c + 1) if (p == 0 or p >= length[c]) else (node[c, p] + 1)
                h = (h ^ np.uint64(q + 7 * o)) * K2
                h ^= h >> np.uint64(29)
            for i in range(auxc.shape[1]):
                a = auxc[v, i]
                if a == 0:
                    break
                if a > 0:
                    val = np.uint64(aux[t, a - 1])
                elif a > -100:
                    val = np.uint64(cur[-a - 1])
                elif a > -200:
                    val = curw[-a - 101]
                elif a == -200:
                    val = np.uint64(page)
                elif a == -201:
                    val = np.uint64(t // stretch_len)
                elif a == -202:  # the first sign of the passage, once it has been read
                    val = np.uint64(ids[pstart] + 1) if t > pstart else np.uint64(0)
                elif a == -203:  # its second sign
                    val = np.uint64(ids[pstart + 1] + 1) if t > pstart + 1 else np.uint64(0)
                elif a == -204:  # the class of the passage's meaning: its signs' vectors superposed, cut by hyperplanes
                    val = np.uint64(mstate[0])
                elif a <= -100000:  # a sign so far back, known only by a few bits of where its vector lies
                    kk = -a - 100000
                    val = np.uint64(like[kk // 64, ids[t - kk % 64]] + 1) if t - kk % 64 >= 0 else np.uint64(0)
                else:  # a mark of a class of signs the model keeps track of
                    k, kind = (-a - 300) // 3, (-a - 300) % 3
                    at = last_member[k]
                    if at < 0:
                        val = np.uint64(15) if kind == 0 else np.uint64(0)
                    elif kind == 0:  # signs since its last member: 0 to 5 as they are, then two buckets to each doubling
                        gone = t - at - 1
                        if gone >= 6:
                            b = 6 + np.int64(np.log2(gone - 4) * 2)
                            gone = b if b < 15 else 15
                        val = np.uint64(gone)
                    elif kind == 1:  # which member it was
                        val = np.uint64(ids[at] + 1)
                    else:  # the sign that followed it
                        val = np.uint64(ids[at + 1] + 1) if at + 1 < t else np.uint64(0)
                h = (h ^ (val + np.uint64(977 * (a + 300)))) * K3
                h ^= h >> np.uint64(29)
            k = wordk[v]
            if k >= 1:
                h = (h ^ wh) * K2
                h ^= h >> np.uint64(31)
            if k >= 2:
                h = (h ^ pw1) * K3
                h ^= h >> np.uint64(31)
            if k >= 3:
                h = (h ^ pw2) * K1
                h ^= h >> np.uint64(31)
            hv[v] = h
            vm[v] = 0
        for r in range(R):  # what followed the last runs[r] signs, if that context is kept
            k = runs[r]
            rp[r], ri[r], ralive[r] = -1, -1, 0
            if t >= k:
                h = np.uint64(0x9F1 + r) * K1
                for i in range(1, k + 1):
                    h = (h ^ np.uint64(ids[t - i] + 1)) * K2
                    h ^= h >> np.uint64(29)
                ri[r] = np.int64(h >> np.uint64(64 - rbits))
                rk[r] = np.uint32((h & np.uint64(255)) | np.uint64(1))
                e = rtab[r, ri[r]]
                if (e & np.uint32(255)) == rk[r]:
                    rp[r] = np.int64((e >> np.uint32(8)) & np.uint32(65535))
                    c = np.int64(e >> np.uint32(24))
                    rc[r] = c - 1 if c <= 4 else (4 if c < 8 else (5 if c < 16 else (6 if c < 32 else 7)))
                    ralive[r] = 1
        ps = ids[mptr] if mlen > 0 else -1
        mb = 0
        if mlen > 0:
            mb = 1
            m = mlen
            while m > 1 and mb < MB - 1:
                m = (m * 2) // 3
                mb += 1
        agree = ps >= 0
        prev_class, prev_sign = 0, 0
        if t > 0:
            c = ids[t - 1]
            prev_sign = c
            prev_class = (node[c, 9] if length[c] > 9 else nodes + c) & 1023
        last_kind = 0
        if BLD > 0 and t > 0:
            c = ids[t - 1]
            last_kind = (node[c, BLD] if length[c] > BLD else nodes + c) + 1
        if FG == 1:
            gk = fkind[ids[t - 1]] if t > 0 else 0
        if FM == 1:
            lsg = ids[t - 1] if t > 0 else 0
        if FM2 == 1:
            lsg2 = ids[t - 2] if t > 1 else 0
        if FLD == 1:  # the field as it stands before this sign: each time scale's block of unit length
            for sc in range(FS):
                nn = 0.0
                for i in range(FD):
                    nn += fstate[sc, i] * fstate[sc, i]
                nn = 1.0 / np.sqrt(nn) if nn > 0.0 else 0.0
                finv[sc] = nn
                for i in range(FD):
                    fx[sc * FD + i] = fstate[sc, i] * nn
                    gx[sc * FD + i] = 0.0
            if AH > 0:  # attention: the last sign's query against the key of each sign in reach gives the weights with which their vectors are superposed
                ana = 0
                if not (ASK == 1 and FR == 1 and t > 0 and ids[t - 1] == page_sign):
                    for a in range(AW):
                        if t - 1 - ASK - a < 0:
                            break
                        ana += 1
                        if FR == 1 and ids[t - 1 - ASK - a] == page_sign:
                            break
                lq = ids[t - 1] if t > 0 else 0
                for h in range(AH):
                    o = (FS + h) * FD
                    for i in range(FD):
                        aat[h, i] = 0.0
                        fx[o + i] = 0.0
                        gx[o + i] = 0.0
                    if ana == 0:
                        continue
                    mx = -1e300
                    for a in range(ana):
                        c = ids[t - 1 - ASK - a]
                        z = ab[h, a]
                        for k in range(AK):
                            z += aq[h, lq, k] * ak[h, c, k]
                        aal[h, a] = z
                        if z > mx:
                            mx = z
                    tot = 0.0
                    for a in range(ana):
                        aal[h, a] = np.exp(aal[h, a] - mx)
                        tot += aal[h, a]
                    for a in range(ana):
                        aal[h, a] /= tot
                        c = ids[t - 1 - ASK - a]
                        w_ = aal[h, a]
                        for i in range(FD):
                            aat[h, i] += w_ * fvec[c, i]
                    nn = 0.0
                    for i in range(FD):
                        nn += aat[h, i] * aat[h, i]
                    nn = 1.0 / np.sqrt(nn) if nn > 0.0 else 0.0
                    ainv[h] = nn
                    for i in range(FD):
                        fx[o + i] = aat[h, i] * nn
        if HH > 0:  # the hidden units' values for this sign
            for k in range(HH):
                z = hidb[k]
                for i in range(FX):
                    z += hidw[k, i] * fx[i]
                hh[k] = np.tanh(z)
                hgr[k] = 0.0
        if TOP == 1:  # the shares of the topics before this sign: a softmax of linear readings of the field
            mx = -1e300
            for k in range(TK):
                z = tb[k]
                for i in range(FX):
                    z += tg[k, i] * fx[i]
                tw0[k] = z
                if z > mx:
                    mx = z
            tot = 0.0
            for k in range(TK):
                tw0[k] = np.exp(tw0[k] - mx)
                tot += tw0[k]
            for k in range(TK):
                tw0[k] /= tot
                tw[k] = tw0[k]
            tnp = 0
        total = 0.0
        s = ids[t] if given else -1
        j, d = root, 0
        while True:
            y = bit[s, d] if given else 0
            top = 0  # how many views of the chain have met their context at this question
            p0 = base[j]
            if p0 < 1e-4:
                p0 = 1e-4
            if p0 > 1 - 1e-4:
                p0 = 1 - 1e-4
            s0 = _st(p0)
            x[V] = s0
            last = s0
            for v in range(V):
                if trie[v] != 0:
                    if vm[v] == 0:
                        i, ck, there = _slot(cell, start[v], hv[v], j, vbits[v])
                        slot[v], tk[v] = i, ck
                        if there:
                            e = cell[i]
                            fresh[v] = 0
                            if (e & LEAF) != 0:  # from here on one follower only has been met: its path stands for the cells below
                                vm[v], lf[v], lc[v], ls[v], lck[v], ld[v] = 1, np.int64((e >> np.uint32(8)) & np.uint32(65535)), np.int64((e >> np.uint32(24)) & np.uint32(127)), i, ck, d
                                state[v] = lc[v] if bit[lf[v], d] == 1 else lc[v] * (L + 1)
                            else:
                                state[v] = np.int64((e >> np.uint32(8)) & np.uint32(255)) * (L + 1) + np.int64((e >> np.uint32(16)) & np.uint32(255))
                        else:
                            fresh[v], state[v], vm[v] = 1, 0, 3
                    elif vm[v] == 1:
                        fresh[v] = 0
                        state[v] = lc[v] if bit[lf[v], d] == 1 else lc[v] * (L + 1)
                    else:
                        fresh[v], state[v] = 1, 0
                else:
                    h = (hv[v] ^ np.uint64(j + 1)) * K3
                    h ^= h >> np.uint64(32)
                    i = start[v] + np.int64(h >> np.uint64(64 - vbits[v]))
                    ck = np.uint32((h & np.uint64(255)) | np.uint64(1))
                    e = cell[i]
                    if (e & np.uint32(255)) != ck:
                        i2 = i ^ 1
                        e2 = cell[i2]
                        if (e2 & np.uint32(255)) == ck:
                            i, e = i2, e2
                        elif ((e2 >> np.uint32(8)) & np.uint32(255)) + (e2 >> np.uint32(16)) < ((e >> np.uint32(8)) & np.uint32(255)) + (e >> np.uint32(16)):
                            i, e = i2, e2
                    slot[v] = i
                    if (e & np.uint32(255)) == ck:
                        fresh[v] = 0
                        state[v] = np.int64((e >> np.uint32(8)) & np.uint32(255)) * (L + 1) + np.int64(e >> np.uint32(16))
                    else:
                        fresh[v] = 1
                        state[v] = 0
                st_ = state[v]
                if chain[v] == 1:
                    sv[v] = last
                elif anchor[v] >= 0:
                    sv[v] = x[anchor[v]]
                else:
                    sv[v] = s0
                z = _clip(w_prev[v, st_] * sv[v] + w_own[v, st_], 14.0)
                x[v] = z
                pv[v] = _sq(z)
                if chain[v] == 1:
                    last = z
                    if st_ != 0:
                        top += 1
            me = -1
            if agree:
                me = bit[ps, d]
                zm = _st(match_worth[mb])
                x[V + 1] = zm if me == 1 else -zm
            else:
                x[V + 1] = 0.0
            x[V + 2] = 0.3
            for r in range(R):
                if ralive[r] == 1:
                    zr = _st(rworth[r, rc[r]])
                    x[V + 3 + r] = zr if bit[rp[r], d] == 1 else -zr
                else:
                    x[V + 3 + r] = 0.0
            if B > 0:  # every content sign met in this passage says what it has seen follow passages it stood in; what they say is added
                acc0, acc1, acc2, nb = 0.0, 0.0, 0.0, 0
                for q in range(B):
                    bsl[q] = -1
                    c = cur[q]
                    if c == 0 or (bscope == 1 and curp[q] != page):
                        continue
                    h = ((np.uint64(c) * K1) ^ np.uint64(j + 1)) * K3
                    if BLD > 0:  # what the sign has seen follow, in passages where it stood, after a last sign of this kind
                        h = (h ^ (np.uint64(last_kind) * K2)) * K1
                    h ^= h >> np.uint64(32)
                    i = np.int64(h >> np.uint64(64 - bbits))
                    ck = np.uint32((h & np.uint64(255)) | np.uint64(1))
                    e = bcell[i]
                    if (e & np.uint32(255)) != ck:
                        i2 = i ^ 1
                        e2 = bcell[i2]
                        if (e2 & np.uint32(255)) == ck:
                            i, e = i2, e2
                        elif ((e2 >> np.uint32(8)) & np.uint32(255)) + (e2 >> np.uint32(16)) < ((e >> np.uint32(8)) & np.uint32(255)) + (e >> np.uint32(16)):
                            i, e = i2, e2
                    bsl[q], bkk[q] = i, ck
                    st_ = 0
                    bth[q] = 0
                    if (e & np.uint32(255)) == ck:
                        st_ = np.int64((e >> np.uint32(8)) & np.uint32(255)) * (L + 1) + np.int64(e >> np.uint32(16))
                        bth[q] = 1
                    bst[q] = st_
                    z = _clip(wb_prev[st_] * s0 + wb_own[st_], 14.0)
                    bz[q] = z
                    if st_ != 0:
                        if q < 8:
                            acc0 += z - s0
                        elif q < 16:
                            acc1 += z - s0
                        else:
                            acc2 += z - s0
                        nb += 1
                o = V + 3 + R
                x[o], x[o + 1], x[o + 2] = _clip(s0 + acc0, 14.0), _clip(s0 + acc1, 14.0), _clip(s0 + acc2, 14.0)
                x[o + 3] = s0 + (acc0 + acc1 + acc2) / nb if nb > 0 else s0
            if FAM == 1:  # the same, each sign speaking for its family: what follows passages in which a sign of that family stood
                acc0, acc1, acc2, nb = 0.0, 0.0, 0.0, 0
                for q in range(B):
                    fsl[q] = -1
                    c = cur[q]
                    if c == 0 or (bscope == 1 and curp[q] != page):
                        continue
                    h = ((np.uint64(bfam[c - 1] + 1) * K2) ^ np.uint64(j + 1)) * K1
                    h ^= h >> np.uint64(32)
                    i = np.int64(h >> np.uint64(64 - bbits))
                    ck = np.uint32((h & np.uint64(255)) | np.uint64(1))
                    e = fcell[i]
                    if (e & np.uint32(255)) != ck:
                        i2 = i ^ 1
                        e2 = fcell[i2]
                        if (e2 & np.uint32(255)) == ck:
                            i, e = i2, e2
                        elif ((e2 >> np.uint32(8)) & np.uint32(255)) + (e2 >> np.uint32(16)) < ((e >> np.uint32(8)) & np.uint32(255)) + (e >> np.uint32(16)):
                            i, e = i2, e2
                    fsl[q], fkk[q] = i, ck
                    st_ = 0
                    fth[q] = 0
                    if (e & np.uint32(255)) == ck:
                        st_ = np.int64((e >> np.uint32(8)) & np.uint32(255)) * (L + 1) + np.int64(e >> np.uint32(16))
                        fth[q] = 1
                    fst[q] = st_
                    z = _clip(wf_prev[st_] * s0 + wf_own[st_], 14.0)
                    fz[q] = z
                    if st_ != 0:
                        if q < 8:
                            acc0 += z - s0
                        elif q < 16:
                            acc1 += z - s0
                        else:
                            acc2 += z - s0
                        nb += 1
                o = V + 3 + R + 4
                x[o], x[o + 1], x[o + 2] = _clip(s0 + acc0, 14.0), _clip(s0 + acc1, 14.0), _clip(s0 + acc2, 14.0)
                x[o + 3] = s0 + (acc0 + acc1 + acc2) / nb if nb > 0 else s0
            if WB > 0:  # every long word last met says what it has seen follow where it stood
                acc0, acc1, acc2, nb = 0.0, 0.0, 0.0, 0
                for q in range(WB):
                    wsl[q] = -1
                    c = curw[q]
                    if c == 0:
                        continue
                    h = ((c * K3) ^ np.uint64(j + 1)) * K2
                    h ^= h >> np.uint64(32)
                    i = np.int64(h >> np.uint64(64 - bbits))
                    ck = np.uint32((h & np.uint64(255)) | np.uint64(1))
                    e = wcell[i]
                    if (e & np.uint32(255)) != ck:
                        i2 = i ^ 1
                        e2 = wcell[i2]
                        if (e2 & np.uint32(255)) == ck:
                            i, e = i2, e2
                        elif ((e2 >> np.uint32(8)) & np.uint32(255)) + (e2 >> np.uint32(16)) < ((e >> np.uint32(8)) & np.uint32(255)) + (e >> np.uint32(16)):
                            i, e = i2, e2
                    wsl[q], wkk[q] = i, ck
                    st_ = 0
                    wth[q] = 0
                    if (e & np.uint32(255)) == ck:
                        st_ = np.int64((e >> np.uint32(8)) & np.uint32(255)) * (L + 1) + np.int64(e >> np.uint32(16))
                        wth[q] = 1
                    wst[q] = st_
                    z = _clip(ww_prev[st_] * s0 + ww_own[st_], 14.0)
                    wz[q] = z
                    if st_ != 0:
                        if q < 8:
                            acc0 += z - s0
                        elif q < 16:
                            acc1 += z - s0
                        else:
                            acc2 += z - s0
                        nb += 1
                o = V + 3 + R + (4 if B > 0 else 0) + 4 * FAM
                x[o], x[o + 1], x[o + 2] = _clip(s0 + acc0, 14.0), _clip(s0 + acc1, 14.0), _clip(s0 + acc2, 14.0)
                x[o + 3] = s0 + (acc0 + acc1 + acc2) / nb if nb > 0 else s0
            zf = 0.0
            if FLD == 1:  # what the field says about this question, on top of the bare estimate
                for i in range(FX):
                    zf += fw[j, i] * fx[i]
                if FG == 1:  # and what it says after a last sign of this kind
                    for i in range(FX):
                        zf += fgw[j * NG + gk, i] * fx[i]
                if FM2 == 1:  # and what it says read through the gains of the last two signs, multiplied
                    for i in range(FX):
                        zf += fwm[j, i] * fgh[lsg, i] * fgh2[lsg2, i] * fx[i]
                elif FM == 1:  # and what it says read through the last sign's own gains
                    for i in range(FX):
                        zf += fwm[j, i] * fgh[lsg, i] * fx[i]
                if HH > 0:  # and what the hidden units say
                    for k in range(HH):
                        zf += hidv[j, k] * hh[k]
                x[NI - 1 - TOP] = _clip(s0 + zf, 14.0)
                if TOP == 1:  # each topic's own estimate, mixed by the shares as they stand after the questions answered so far
                    pm = 0.0
                    for k in range(TK):
                        pt = _sq(_clip(s0 + zf + ta[j, k], 14.0))
                        tpp[tnp, k] = pt
                        pm += tw[k] * pt
                    if pm < 1e-6:
                        pm = 1e-6
                    if pm > 1 - 1e-6:
                        pm = 1 - 1e-6
                    x[NI - 1] = _st(pm)
            ia = j
            ib = top * MB + (mb if agree else 0)
            ic = prev_class
            za, zb, zc = 0.0, 0.0, 0.0
            for i in range(NI):
                za += Wa[ia, i] * x[i]
                zb += Wb[ib, i] * x[i]
                zc += Wc[ic, i] * x[i]
            za, zb, zc = _clip(za, 14.0), _clip(zb, 14.0), _clip(zc, 14.0)
            z = U[ib, 0] * za + U[ib, 1] * zb + U[ib, 2] * zc
            p = _sq(z)
            pf = p
            lo, fr, rb = 0, 0.0, 0
            if refine == 1:  # two tables say what the joined estimate has been worth, by question and by the sign before
                r = (_clip(z, 7.999) + 8.0) * 2.0
                lo = np.int64(r)
                fr = r - lo
                rb = np.int64(((np.uint64(prev_sign + 1) * K1) ^ (np.uint64(j + 1) * K2)) >> np.uint64(64 - 18))
                pa = Ra[j, lo] * (1.0 - fr) + Ra[j, lo + 1] * fr
                pb = Rb[rb, lo] * (1.0 - fr) + Rb[rb, lo + 1] * fr
                pf = 0.5 * p + 0.2 * pa + 0.3 * pb
            if pf < 1e-6:
                pf = 1e-6
            if pf > 1 - 1e-6:
                pf = 1 - 1e-6
            if not given:
                y = 1 if rnd[t - write_from, d] < _sq(_st(pf) / temperature) else 0
            total -= np.log2(pf) if y == 1 else np.log2(1.0 - pf)
            if TOP == 1:  # the answer is evidence about the topic: the shares after it
                tot = 0.0
                for k in range(TK):
                    tw[k] *= tpp[tnp, k] if y == 1 else 1.0 - tpp[tnp, k]
                    tot += tw[k]
                if tot > 0.0:
                    for k in range(TK):
                        tw[k] /= tot
                tpn[tnp], tpy[tnp] = j, y
                tnp += 1
            if learn:
                e_ = y - p
                U[ib, 0] += lr_mix * e_ * za
                U[ib, 1] += lr_mix * e_ * zb
                U[ib, 2] += lr_mix * e_ * zc
                ea, eb, ec = y - _sq(za), y - _sq(zb), y - _sq(zc)
                for i in range(NI):
                    Wa[ia, i] += lr_mix * ea * x[i]
                    Wb[ib, i] += lr_mix * eb * x[i]
                    Wc[ic, i] += lr_mix * ec * x[i]
                if refine == 1:
                    Ra[j, lo] += (y - Ra[j, lo]) * 0.02 * (1.0 - fr)
                    Ra[j, lo + 1] += (y - Ra[j, lo + 1]) * 0.02 * fr
                    Rb[rb, lo] += (y - Rb[rb, lo]) * 0.02 * (1.0 - fr)
                    Rb[rb, lo + 1] += (y - Rb[rb, lo + 1]) * 0.02 * fr
                for v in range(V):
                    st_ = state[v]
                    ev = y - pv[v]
                    w_prev[v, st_] += lr_unit * ev * sv[v]
                    w_own[v, st_] += lr_unit * ev
                    if trie[v] != 0:
                        m = vm[v]
                        if m == 0:
                            _count(cell, slot[v], tk[v], y, L, fold)
                        elif m == 3:  # the first question without a cell: the follower is kept here once it is known
                            pi[v], pk[v], vm[v] = slot[v], tk[v], 2
                        elif m == 1 and bit[lf[v], d] != y:  # the follower kept is not this sign: its path is opened as far as here
                            f, c = lf[v], lc[v]
                            c1 = c + 1 if c < L else L
                            for dd in range(ld[v], d):
                                i, ck, there = _slot(cell, start[v], hv[v], node[f, dd], vbits[v])
                                cell[i] = ck | (np.uint32(c1) << np.uint32(16 if bit[f, dd] == 1 else 8))
                            cf = c
                            if c > 2:
                                if fold == 1:
                                    cf = c // 2 + 1
                                elif fold == 2:
                                    cf = c - (c + 3) // 4
                                elif fold == 3:
                                    cf = 2
                            i, ck, there = _slot(cell, start[v], hv[v], j, vbits[v])
                            if y == 1:
                                cell[i] = ck | (np.uint32(cf) << np.uint32(8)) | (np.uint32(1) << np.uint32(16))
                            else:
                                cell[i] = ck | (np.uint32(1) << np.uint32(8)) | (np.uint32(cf) << np.uint32(16))
                            if d + 1 < length[f]:
                                i, ck, there = _slot(cell, start[v], hv[v], node[f, d + 1], vbits[v])
                                cell[i] = ck | (np.uint32(f) << np.uint32(8)) | (np.uint32(c) << np.uint32(24)) | LEAF
                            nx_ = child[j, y]
                            if nx_ >= 0:
                                i, ck, there = _slot(cell, start[v], hv[v], nx_, vbits[v])
                                pi[v], pk[v], vm[v] = i, ck, 2
                            else:
                                vm[v] = 4
                        continue
                    i = slot[v]
                    if fresh[v] == 1:
                        h = (hv[v] ^ np.uint64(j + 1)) * K3
                        h ^= h >> np.uint64(32)
                        a0, a1 = 0, 0
                        ck = np.uint32((h & np.uint64(255)) | np.uint64(1))
                    else:
                        e = cell[i]
                        ck = e & np.uint32(255)
                        a0, a1 = np.int64((e >> np.uint32(8)) & np.uint32(255)), np.int64(e >> np.uint32(16))
                    if y == 1:
                        if a1 < L:
                            a1 += 1
                        if a0 > 2:
                            if fold == 1:
                                a0 = a0 // 2 + 1
                            elif fold == 2:
                                a0 = a0 - (a0 + 3) // 4
                            elif fold == 3:
                                a0 = 2
                    else:
                        if a0 < L:
                            a0 += 1
                        if a1 > 2:
                            if fold == 1:
                                a1 = a1 // 2 + 1
                            elif fold == 2:
                                a1 = a1 - (a1 + 3) // 4
                            elif fold == 3:
                                a1 = 2
                    cell[i] = ck | (np.uint32(a0) << np.uint32(8)) | (np.uint32(a1) << np.uint32(16))
                for q in range(B):
                    i = bsl[q]
                    if i < 0:
                        continue
                    st_ = bst[q]
                    ev = y - _sq(bz[q])
                    wb_prev[st_] += lr_unit * ev * s0
                    wb_own[st_] += lr_unit * ev
                    a0, a1 = 0, 0
                    if bth[q] == 1:
                        e = bcell[i]
                        a0, a1 = np.int64((e >> np.uint32(8)) & np.uint32(255)), np.int64(e >> np.uint32(16))
                    if y == 1:
                        if a1 < L:
                            a1 += 1
                        if a0 > 2 and fold == 1:
                            a0 = a0 // 2 + 1
                    else:
                        if a0 < L:
                            a0 += 1
                        if a1 > 2 and fold == 1:
                            a1 = a1 // 2 + 1
                    bcell[i] = bkk[q] | (np.uint32(a0) << np.uint32(8)) | (np.uint32(a1) << np.uint32(16))
                for q in range(B * FAM):
                    i = fsl[q]
                    if i < 0:
                        continue
                    st_ = fst[q]
                    ev = y - _sq(fz[q])
                    wf_prev[st_] += lr_unit * ev * s0
                    wf_own[st_] += lr_unit * ev
                    a0, a1 = 0, 0
                    if fth[q] == 1:
                        e = fcell[i]
                        a0, a1 = np.int64((e >> np.uint32(8)) & np.uint32(255)), np.int64(e >> np.uint32(16))
                    if y == 1:
                        if a1 < L:
                            a1 += 1
                        if a0 > 2 and fold == 1:
                            a0 = a0 // 2 + 1
                    else:
                        if a0 < L:
                            a0 += 1
                        if a1 > 2 and fold == 1:
                            a1 = a1 // 2 + 1
                    fcell[i] = fkk[q] | (np.uint32(a0) << np.uint32(8)) | (np.uint32(a1) << np.uint32(16))
                for q in range(WB):
                    i = wsl[q]
                    if i < 0:
                        continue
                    st_ = wst[q]
                    ev = y - _sq(wz[q])
                    ww_prev[st_] += lr_unit * ev * s0
                    ww_own[st_] += lr_unit * ev
                    a0, a1 = 0, 0
                    if wth[q] == 1:
                        e = wcell[i]
                        a0, a1 = np.int64((e >> np.uint32(8)) & np.uint32(255)), np.int64(e >> np.uint32(16))
                    if y == 1:
                        if a1 < L:
                            a1 += 1
                        if a0 > 2 and fold == 1:
                            a0 = a0 // 2 + 1
                    else:
                        if a0 < L:
                            a0 += 1
                        if a1 > 2 and fold == 1:
                            a1 = a1 // 2 + 1
                    wcell[i] = wkk[q] | (np.uint32(a0) << np.uint32(8)) | (np.uint32(a1) << np.uint32(16))
                if FLD == 1:  # the field's unit: one step down its own logistic loss
                    ef = (y - _sq(_clip(s0 + zf, 14.0))) * flr
                    if FL > 0:
                        eg = ef / flr
                        for i in range(FX):
                            gx[i] += eg * fw[j, i]
                        if FG == 1:
                            for i in range(FX):
                                gx[i] += eg * fgw[j * NG + gk, i]
                        if FM2 == 1:
                            for i in range(FX):
                                gx[i] += eg * fwm[j, i] * fgh[lsg, i] * fgh2[lsg2, i]
                        elif FM == 1:
                            for i in range(FX):
                                gx[i] += eg * fwm[j, i] * fgh[lsg, i]
                    if HH > 0:  # the question's reading of the hidden units steps, and says what it wanted of them
                        eh = ef / flr
                        for k in range(HH):
                            hgr[k] += eh * hidv[j, k]
                            hidv[j, k] += hlr * eh * hh[k]
                    for i in range(FX):
                        fw[j, i] += ef * fx[i]
                    if FG == 1:
                        for i in range(FX):
                            fgw[j * NG + gk, i] += ef * fx[i]
                    if FM2 == 1:  # the three factors step along their own gradients, each from the others' values before the step
                        for i in range(FX):
                            a_ = fwm[j, i]
                            b_ = fgh[lsg, i]
                            c_ = fgh2[lsg2, i]
                            fwm[j, i] += ef * b_ * c_ * fx[i]
                            fgh[lsg, i] += ef * a_ * c_ * fx[i]
                            fgh2[lsg2, i] += ef * a_ * b_ * fx[i]
                    elif FM == 1:  # both factors step along their own gradients, each from the other's value before the step
                        for i in range(FX):
                            a_ = fwm[j, i]
                            fwm[j, i] += ef * fgh[lsg, i] * fx[i]
                            fgh[lsg, i] += ef * a_ * fx[i]
                base_n[j] += 1.0
                r_ = 1.0 / (base_n[j] + 1.5)
                if r_ < 0.0005:
                    r_ = 0.0005
                base[j] += (y - base[j]) * r_
                if agree:
                    match_worth[mb] += ((1.0 if me == y else 0.0) - match_worth[mb]) * 0.01
                    if match_worth[mb] > 0.9999:
                        match_worth[mb] = 0.9999
                    if match_worth[mb] < 0.5:
                        match_worth[mb] = 0.5
            if agree and me != y:
                agree = False
            for r in range(R):
                if ralive[r] == 1:
                    right = bit[rp[r], d] == y
                    if learn:
                        rworth[r, rc[r]] += ((1.0 if right else 0.0) - rworth[r, rc[r]]) * 0.01
                        if rworth[r, rc[r]] > 0.9999:
                            rworth[r, rc[r]] = 0.9999
                        if rworth[r, rc[r]] < 0.5:
                            rworth[r, rc[r]] = 0.5
                    if not right:
                        ralive[r] = 0
            nx = child[j, y]
            if nx < 0:
                s = -nx - 1
                break
            j = nx
            d += 1
        if not given:
            ids[t] = s
        for k in range(tracked.shape[0]):
            if tracked[k, s] > 0:
                last_member[k] = t
        bits[t - begin] = total
        if learn:
            for v in range(V):
                if trie[v] != 0:
                    if vm[v] == 1:  # the follower kept was this sign: once more
                        c = lc[v] + 1 if lc[v] < L else L
                        cell[ls[v]] = lck[v] | (np.uint32(lf[v]) << np.uint32(8)) | (np.uint32(c) << np.uint32(24)) | LEAF
                    elif vm[v] == 2:  # a follower not met here before: one cell keeps it
                        e = cell[pi[v]]
                        if trie[v] == 2 and e != 0:  # the cell it would take has counted more than once: that one stays, a little less surely
                            if (e & LEAF) != 0:
                                c = np.int64((e >> np.uint32(24)) & np.uint32(127))
                                if c > 1:
                                    cell[pi[v]] = (e & np.uint32(0x80FFFFFF)) | (np.uint32(c - 1) << np.uint32(24))
                                    continue
                            else:
                                a0, a1 = np.int64((e >> np.uint32(8)) & np.uint32(255)), np.int64((e >> np.uint32(16)) & np.uint32(255))
                                if a0 + a1 > 1:
                                    if a0 >= a1:
                                        a0 -= 1
                                    else:
                                        a1 -= 1
                                    cell[pi[v]] = (e & np.uint32(255)) | (np.uint32(a0) << np.uint32(8)) | (np.uint32(a1) << np.uint32(16))
                                    continue
                        cell[pi[v]] = pk[v] | (np.uint32(s) << np.uint32(8)) | (np.uint32(1) << np.uint32(24)) | LEAF
            for r in range(R):  # the fact itself: after this context came s
                if ri[r] < 0:
                    continue
                e = rtab[r, ri[r]]
                c = np.int64(e >> np.uint32(24))
                if (e & np.uint32(255)) == rk[r]:
                    q = np.int64((e >> np.uint32(8)) & np.uint32(65535))
                    if q == s:
                        if c < 255:
                            c += 1
                    elif c > 1:
                        c = c // 2
                    else:
                        q, c = s, 1
                    rtab[r, ri[r]] = rk[r] | (np.uint32(q) << np.uint32(8)) | (np.uint32(c) << np.uint32(24))
                elif c <= 1:  # an empty cell, or another context met once: this one takes it
                    rtab[r, ri[r]] = rk[r] | (np.uint32(s) << np.uint32(8)) | (np.uint32(1) << np.uint32(24))
                else:  # another context met more often keeps the cell, a little less surely
                    rtab[r, ri[r]] = (e & np.uint32(0xFFFFFF)) | (np.uint32(c - 1) << np.uint32(24))
        if mlen > 0 and ids[mptr] == s:  # the longest stretch met before
            mlen += 1
            mptr += 1
        else:
            mlen = 0
        if t + 1 >= match_min:
            h = np.uint64(0x1234567)
            for i in range(match_min):
                h = (h ^ np.uint64(ids[t - i] + 1)) * K2
                h ^= h >> np.uint64(29)
            mi = np.int64(h >> np.uint64(64 - 22))
            if mlen == 0:
                cand = mtab[mi]
                if cand >= 0 and cand <= t:
                    m = 0
                    while m < 48 and cand - 1 - m >= 0 and ids[cand - 1 - m] == ids[t - m]:
                        m += 1
                    if m >= match_min:
                        mlen, mptr = m, cand
            mtab[mi] = t + 1
        if TOP == 1 and learn:  # the topics learn: each topic's terms by the share it had in the end, the shares' reading toward those final shares
            for q_ in range(tnp):
                jn, yy = tpn[q_], tpy[q_]
                for k in range(TK):
                    ta[jn, k] += tlr * tw[k] * (yy - tpp[q_, k])
            for k in range(TK):
                eg = tw[k] - tw0[k]
                if TGX == 1 and FL > 0:  # and the field's vectors learn from what the shares wanted of the field
                    for i in range(FX):
                        gx[i] += eg * tg[k, i]
                eg *= tglr
                tb[k] += eg
                for i in range(FX):
                    tg[k, i] += eg * fx[i]
        if HH > 0 and learn:  # each hidden unit's reading of the field steps by what the questions wanted of the unit
            for k in range(HH):
                dk = hgr[k] * (1.0 - hh[k] * hh[k])
                if FL > 0:
                    for i in range(FX):
                        gx[i] += dk * hidw[k, i]
                dk *= hwlr
                hidb[k] += dk
                for i in range(FX):
                    hidw[k, i] += dk * fx[i]
        if FL > 0 and learn:  # the vectors of the last FL signs take a step along what the readouts wanted of the field, each by its weight in it
            for sc in range(FS):
                dt = 0.0
                for i in range(FD):
                    dt += fx[sc * FD + i] * gx[sc * FD + i]
                for i in range(FD):  # through the normalisation of the scale's block
                    gx[sc * FD + i] = (gx[sc * FD + i] - fx[sc * FD + i] * dt) * finv[sc] * vlr
            if AH > 0 and ana > 0:  # attention learns: the weights move toward the signs whose vectors the readouts wanted more of, and those vectors move too
                lq = ids[t - 1]
                for h in range(AH):
                    o = (FS + h) * FD
                    dt = 0.0
                    for i in range(FD):
                        dt += fx[o + i] * gx[o + i]
                    ga = 0.0
                    for i in range(FD):
                        gx[o + i] = (gx[o + i] - fx[o + i] * dt) * ainv[h]
                        ga += aat[h, i] * gx[o + i]
                    for a in range(ana):
                        c = ids[t - 1 - ASK - a]
                        vg = 0.0
                        for i in range(FD):
                            vg += fvec[c, i] * gx[o + i]
                        ds = aal[h, a] * (vg - ga) * alr
                        ab[h, a] += ds
                        if AKL == 1:
                            for k in range(AK):
                                q_ = aq[h, lq, k]
                                aq[h, lq, k] += ds * ak[h, c, k]
                                ak[h, c, k] += ds * q_
                        else:
                            for k in range(AK):
                                aq[h, lq, k] += ds * ak[h, c, k]
                        wv = aal[h, a] * vlr
                        for i in range(FD):
                            fvec[c, i] += wv * gx[o + i]
            for a in range(FL):
                if t - 1 - a < 0:
                    break
                c = ids[t - 1 - a]
                pj = -1
                if FP == 1 and t - 2 - a >= 0:  # the pair that ended at that place
                    hp = (np.uint64(ids[t - 2 - a] + 1) * K1) ^ (np.uint64(c + 1) * K2)
                    hp ^= hp >> np.uint64(29)
                    pj = np.int64(hp & pmask)
                tj = -1
                if FT == 1 and t - 3 - a >= 0:  # the run of three that ended at that place
                    ht = (np.uint64(ids[t - 3 - a] + 1) * K3) ^ (np.uint64(ids[t - 2 - a] + 1) * K1) ^ (np.uint64(c + 1) * K2)
                    ht ^= ht >> np.uint64(29)
                    tj = np.int64(ht & tmask)
                wj = -1
                if FWD == 1 and letter[c] == 0 and t - 2 - a >= 0 and letter[ids[t - 2 - a]] > 0 and not (FR == 1 and c == page_sign):  # a word ended at that place
                    j0 = t - 2 - a
                    while j0 >= 1 and letter[ids[j0 - 1]] > 0 and (t - 2 - a) - j0 < 63:
                        j0 -= 1
                    if j0 == 0 or letter[ids[j0 - 1]] == 0:  # the whole word is in reach: its key, as it was made when it was read
                        hw = np.uint64(0)
                        for jj in range(j0, t - 1 - a):
                            hw = (hw ^ np.uint64(letter[ids[jj]])) * K2
                            hw ^= hw >> np.uint64(29)
                        wj = np.int64(((hw * K1) >> np.uint64(20)) & wmask)
                for sc in range(FS):
                    wa = fdec[sc] ** a
                    if FSV == 1:
                        for i in range(FD):
                            fvs[c, sc * FD + i] += wa * gx[sc * FD + i]
                    else:
                        for i in range(FD):
                            fvec[c, i] += wa * gx[sc * FD + i]
                    if pj >= 0:
                        for i in range(FD):
                            fpv[pj, i] += wa * gx[sc * FD + i]
                    if tj >= 0:
                        for i in range(FD):
                            ftv[tj, i] += wa * gx[sc * FD + i]
                    if wj >= 0:
                        for i in range(FD):
                            fwv[wj, i] += wa * gx[sc * FD + i]
                if FR == 1 and c == page_sign:  # what came before it is no longer in the field
                    break
        if FLD == 1:  # every sign adds its vector to the field, which decays at each time scale
            keep = 0.0 if (FR == 1 and s == page_sign) else 1.0  # with field_reset, a passage-ending sign clears what came before
            if FSV == 1:
                for sc in range(FS):
                    for i in range(FD):
                        fstate[sc, i] = keep * fdec[sc] * fstate[sc, i] + fvs[s, sc * FD + i]
            else:
                for sc in range(FS):
                    for i in range(FD):
                        fstate[sc, i] = keep * fdec[sc] * fstate[sc, i] + fvec[s, i]
            if FP == 1 and t > 0:  # and the pair of the last sign and this one adds its own
                hp = (np.uint64(ids[t - 1] + 1) * K1) ^ (np.uint64(s + 1) * K2)
                hp ^= hp >> np.uint64(29)
                pj = np.int64(hp & pmask)
                for sc in range(FS):
                    for i in range(FD):
                        fstate[sc, i] += fpv[pj, i]
            if FT == 1 and t > 1:  # and the run of the last two signs and this one
                ht = (np.uint64(ids[t - 2] + 1) * K3) ^ (np.uint64(ids[t - 1] + 1) * K1) ^ (np.uint64(s + 1) * K2)
                ht ^= ht >> np.uint64(29)
                tj = np.int64(ht & tmask)
                for sc in range(FS):
                    for i in range(FD):
                        fstate[sc, i] += ftv[tj, i]
        if MB_ > 0 and content[s] > 0:  # a content sign adds its vector to the meaning of the passage
            for i in range(mvec.shape[0]):
                mvec[i] += mvecs[s, i]
            c = 1
            for h in range(MB_):
                z = 0.0
                for i in range(mvec.shape[0]):
                    z += mplanes[h, i] * mvec[i]
                c = c * 2 + (1 if z > 0.0 else 0)
            mstate[0] = c
        if letter[s] > 0:  # the word so far and the words before it
            wh = (wh ^ np.uint64(letter[s])) * K2
            wh ^= wh >> np.uint64(29)
            wl += 1
        elif wh != 0:
            if FWD == 1 and not (FR == 1 and s == page_sign):  # the finished word adds its own vector to the field
                wj = np.int64(((wh * K1) >> np.uint64(20)) & wmask)
                for sc in range(FS):
                    for i in range(FD):
                        fstate[sc, i] += fwv[wj, i]
            if word_min > 0 and wl >= word_min and curw.shape[0] > 0:  # a long word joins the words the page is about
                k = curw.shape[0] - 1
                for i in range(curw.shape[0]):
                    if curw[i] == wh:
                        k = i
                        break
                for i in range(k, 0, -1):
                    curw[i] = curw[i - 1]
                curw[0] = wh
            pw2 = pw1
            pw1 = wh
            wh = np.uint64(0)
            wl = 0
    si[0], si[1], si[2], si[3], si[4] = mptr, mlen, wl, page, pstart
    su[0], su[1], su[2] = wh, pw1, pw2
    return bits


class Mixer:
    """A model of the next sign that learns while it reads. tree: from `tree_by_frequency` or `tree_by_likeness`.
    table: from `views`. letter: for each sign 0, or a number the same for the capital and the small letter (for the
    word views). content: for each sign 1 if it says what a page is about (for the `recent` views). page_sign: the
    sign that ends a passage (for the `page` views); without one a passage is `page_len` signs. stretch_len: the
    length of the longer stretch of the `stretch` views. bits: log2 of
    the cells of a view's table (`high` more for views of three signs and longer and for views of two things at once).
    anchor: the chain view that the other views refine. runs: lengths k for which the model also keeps, one cell a
    context (2^run_bits cells each), which sign followed the last k signs and how often: facts kept as facts.
    compact: where, below some question, a context has met one follower only, one cell keeps that follower in place
    of a cell for every further question on its path, and the path is opened into cells when a second follower comes.
    The counts are the same as without it; a context costs about two cells a follower instead of a path a follower,
    and is looked up only as deep as its followers differ. With compact=2 a sign that would take the place of a cell that
    has counted more than once lowers that cell's count by one instead. more_bits: for each view, so many doublings
    more (or fewer) of its table than `bits` and `high` give. bag: if k > 0, the last k different content signs met
    in the passage each say, by counts kept for the sign and the question (2^bag_bits cells), how the question has been
    answered after passages in which it stood; their evidence is added in the exponent (the passage's signs
    superposed) and given to the joining units, by three stretches of recency and as a mean. bag_passage: only those met
    in this passage (else the last k met, whatever passage they stood in). bag_family: for each sign a family (for
    Chinese, a class of its code by glyph shape); each content sign of the passage then also speaks for its family, in a
    table of its own: the meaning of a passage superposed from what its signs look like. bag_words: if k > 0, the last k
    different long words met (`word_min` letters or more; needs `letter`) are superposed in the same way, in a table of
    their own: for scripts whose meaning stands in words. meaning_vectors: for each sign a vector (for instance its company,
    `neighbour_vectors`); the content signs of the passage are superposed into one meaning vector, which `meaning_bits`
    random hyperplanes cut into a class for the `meaning` views: passages of a like meaning share their counts.
    bag_last_depth: if d > 0, what each content sign of the passage says is kept apart for each kind of last sign (its
    branch at depth d of the code): the passage's meaning and the local context, together. field_vectors, field_scales:
    for each sign a vector, and decays (e.g. 0.5, 0.9, 0.98, 0.995); every sign read adds its vector to a field that
    decays at each of these time scales (a bank of leaky integrators), and at every question a linear unit reads the
    field, normalised scale by scale, and learns online (step `field_rate`) what it says about the answer: a context
    is known by where it stands in a continuous space, so contexts never met but like ones met share what was learned.
    field_gate_depth: if d > 0, a second readout of the field for each kind of last sign (its branch at depth d), added
    to the first: the meaning of the passage read differently after different kinds of sign. field_learn: if K > 0, the
    vectors of the last K signs learn too: after each sign, each takes a step (field_vector_rate) along what the readouts
    would have wanted of the field, through its normalisation, weighted by its share in the field at each time scale.
    field_reset: the field starts afresh after each passage-ending sign (`page_sign`). field_sign_gain: a third readout
    of the field whose weights are multiplied, number by number, by a gain vector of the last sign (starting at one); both
    learn: the field read differently after every sign, for a vector a sign instead of a readout a kind. field_pairs:
    if b > 0, every pair of neighbouring signs also adds a meaning vector of its own to the field, from a hashed table of
    2^b vectors that start at zero and are learned with the signs' vectors (field_learn): a layer of signs above the sign.
    field_triples: the same for runs of three neighbouring signs, in a table of their own. field_words: the same for
    every finished word (a run of letters, by `letter`), added when the word ends: the word layer of an alphabetic script.
    field_sign_gain=2: the gain vector of the sign before the last multiplies in as well, so the field is read differently
    after every pair of last signs for two vectors. field_scale_vectors: every sign has a vector of its own for each time
    scale (all starting from its one vector), so what a sign leaves in the slow scales may differ from what it leaves in
    the fast ones. field_attention: if H > 0, H further blocks beside the time scales, each a superposition of the vectors
    of the last `field_attention_window` signs with weights the last sign chooses: its query (`field_attention_dim`
    numbers) against each sign's key, plus a learned weight for each distance back, through a softmax. Queries, keys and
    distance weights start at equal weights and learn with the vectors (needs field_learn > 0), step
    `field_attention_rate`: which earlier signs matter is decided by the sign just read. field_attention_keys:
    "company" (the keys are the signs' starting vectors seen along `field_attention_dim` random directions and stay; the
    queries start at zero) or "learned" (queries and keys both start small and random and both learn).
    field_attention_last: the sign just read is itself among the signs it weighs (by default only those before it)."""

    STATE = ("cell", "w_prev", "w_own", "base", "base_n", "match_worth", "Wa", "Wb", "Wc", "U", "Ra", "Rb", "mtab", "si", "su", "cur", "curw", "last_member", "rtab", "rworth", "bcell", "wb_prev", "wb_own", "curp", "bfam", "fcell", "wf_prev", "wf_own", "wcell", "ww_prev", "ww_own", "mvec", "mstate", "fstate", "fw", "fgw", "fwm", "fgh", "fpv", "ftv", "fwv", "fgh2", "fvs", "aq", "ak", "ab", "tg", "tb", "ta", "hw", "hb", "hv")

    def __init__(self, tree, table, letter=None, content=None, trackers=None, page_sign=-1, page_len=512, stretch_len=2048, gap=2, word_min=5, bits=22, high=0, anchor=2, limit=30, fold=1, lr_mix=0.002, lr_unit=0.004, match_min=6, refine=True, first=0.25, runs=(), run_bits=24, compact=False, more_bits=None, bag=0, bag_bits=24, bag_passage=True, bag_family=None, bag_words=0, meaning_vectors=None, meaning_bits=10, bag_last_depth=0, field_vectors=None, field_scales=(), field_rate=0.01, field_gate_depth=0, field_learn=0, field_vector_rate=0.01, field_reset=False, field_sign_gain=False, field_pairs=0, field_triples=0, field_words=0, field_scale_vectors=False, field_attention=0, field_attention_window=64, field_attention_dim=32, field_attention_rate=0.01, field_attention_keys="company", field_attention_last=False, field_topics=0, field_topic_rate=0.02, field_topic_gate_rate=0.01, field_topic_vectors=False, field_topic_seed=0, field_hidden=0, field_hidden_rate=None, field_hidden_in_rate=0.01, field_hidden_seed=0, like=None, allocate=True):
        self.tree, self.table = tree, table
        self.like = np.zeros((1, 1), np.int32) if like is None else np.ascontiguousarray(like, np.int32)  # codes by signs (`like_codes`)
        need = [(-c - 100000) // 64 for c in table["auxc"].ravel() if c <= -100000]
        if need and max(need) >= (0 if like is None else len(self.like)):
            raise ValueError("the views use codes of likeness that the model was not given (like=)")
        n, V = len(tree["length"]), len(table["chain"])
        self.n, self.V = n, V
        self.letter = np.zeros(n, np.int64) if letter is None else np.ascontiguousarray(letter, np.int64)
        self.content = np.zeros(n, np.int64) if content is None else np.ascontiguousarray(content, np.int64)
        if trackers is None:
            self.tracked = np.zeros((0, n), np.int8)
        elif isinstance(trackers, dict):  # from ilm.structure.find_trackers: the `since` classes, then the `after` classes
            self.tracked = np.zeros((len(trackers["since"]) + len(trackers["after"]), n), np.int8)
            for k, c in enumerate(list(trackers["since"]) + list(trackers["after"])):
                self.tracked[k, c["members"]] = 1
        else:
            self.tracked = np.ascontiguousarray(trackers, np.int8)
        chain, auxc = table["chain"], table["auxc"]
        order = (table["offs"] > 0).sum(1)
        joint = ((auxc != 0).sum(1) > 0) & ((order > 0) | (table["wordk"] > 0))
        if int(-auxc[auxc > -100000].min(initial=0)) >= 300 + 3 * len(self.tracked):
            raise ValueError("the views use classes of signs that the model was not given (trackers=)")
        self.vbits = np.array([bits + (high if ((chain[v] == 1 and order[v] >= 3) or joint[v]) else 0) for v in range(V)], np.int64)
        if more_bits is not None:  # for each view, so many doublings more (or fewer) of its table
            self.vbits = self.vbits + np.asarray(more_bits, np.int64)
        self.start = np.concatenate([[0], np.cumsum(np.int64(1) << self.vbits)]).astype(np.int64)
        links = np.flatnonzero(chain == 1)
        a = int(links[min(anchor, len(links)) - 1]) if anchor > 0 and len(links) else -1
        self.anchor = np.array([-1 if chain[v] == 1 else a for v in range(V)], np.int64)
        self.runs = np.array(sorted(int(k) for k in runs), np.int64)
        self.trie = np.full(V, int(compact), np.int64)  # 1: compact cells; 2: and a newcomer ages a resident cell instead of taking its place
        if compact and (n > 65536 or limit > 127):
            raise ValueError("compact cells keep a sign below 65,536 and counts up to 127")
        if len(self.runs) and n > 65536:
            raise ValueError("the memories of what followed (runs=) hold signs below 65,536")
        self.par = np.array([limit, int(fold), match_min, int(bool(refine)), gap, word_min, round(lr_mix * 1e6), round(lr_unit * 1e6), page_sign, page_len, stretch_len, run_bits, int(bag), bag_bits, int(bool(bag_passage)), int(bag_family is not None), int(bag_words), int(meaning_bits) if meaning_vectors is not None else 0, int(bag_last_depth), 0, round(field_rate * 1e6), int(field_learn), round(field_vector_rate * 1e6), int(bool(field_reset)), round(field_attention_rate * 1e6), 0 if field_attention_last else 1, 1 if field_attention_keys == "learned" else 0, round(field_topic_rate * 1e6), round(field_topic_gate_rate * 1e6), int(bool(field_topic_vectors)), 0, round(field_hidden_in_rate * 1e6)], np.int64)
        self.config = dict(page_sign=page_sign, page_len=page_len, stretch_len=stretch_len, gap=gap, word_min=word_min, bits=bits, high=high, anchor=anchor, limit=limit, fold=int(fold), lr_mix=lr_mix, lr_unit=lr_unit, match_min=match_min, refine=bool(refine), first=first, runs=[int(k) for k in self.runs], run_bits=run_bits, compact=int(compact), more_bits=None if more_bits is None else [int(b) for b in more_bits], bag=int(bag), bag_bits=bag_bits, bag_passage=bool(bag_passage), bag_words=int(bag_words), meaning_bits=int(meaning_bits), bag_last_depth=int(bag_last_depth), field_scales=[float(x) for x in field_scales], field_rate=float(field_rate), field_gate_depth=int(field_gate_depth), field_learn=int(field_learn), field_vector_rate=float(field_vector_rate), field_reset=bool(field_reset), field_sign_gain=int(field_sign_gain), field_pairs=int(field_pairs), field_triples=int(field_triples), field_words=int(field_words), field_scale_vectors=bool(field_scale_vectors), field_attention=int(field_attention), field_attention_window=int(field_attention_window), field_attention_dim=int(field_attention_dim), field_attention_rate=float(field_attention_rate), field_attention_keys=str(field_attention_keys), field_attention_last=bool(field_attention_last), field_topics=int(field_topics), field_topic_rate=float(field_topic_rate), field_topic_gate_rate=float(field_topic_gate_rate), field_topic_vectors=bool(field_topic_vectors), field_topic_seed=int(field_topic_seed), field_hidden=int(field_hidden), field_hidden_rate=None if field_hidden_rate is None else float(field_hidden_rate), field_hidden_in_rate=float(field_hidden_in_rate), field_hidden_seed=int(field_hidden_seed))
        if field_gate_depth > 0 and len(field_scales) and field_vectors is not None:  # the kinds of sign: the branches of the code at that depth
            d = int(field_gate_depth)
            br = np.array([tree["node"][c, d] if tree["length"][c] > d else -1 - c for c in range(n)])
            _, self.fkind = np.unique(br, return_inverse=True)
            self.fkind = self.fkind.astype(np.int64)
            G = int(self.fkind.max()) + 1
        else:
            self.fkind, G = np.zeros(1, np.int64), 0
        if field_vectors is None or not len(field_scales):
            self.fvec, self.fdec = np.zeros((1, 1)), np.zeros(0)
        else:
            v = np.asarray(field_vectors, np.float64)
            if len(v) != n:
                raise ValueError("field_vectors gives a vector for each sign")
            self.fvec = np.ascontiguousarray(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
            self.fdec = np.asarray(field_scales, np.float64)
        self.fstate = np.zeros((len(self.fdec), self.fvec.shape[1]))
        A = int(field_attention) if len(self.fdec) else 0  # heads of attention: each a block the readouts read beside the time scales
        arng = np.random.default_rng(20261202)
        if A and field_attention_keys == "learned":  # queries and keys both start small and random and both learn
            self.aq = arng.standard_normal((A, n, int(field_attention_dim))) * 0.1
            self.ak = arng.standard_normal((A, n, int(field_attention_dim))) * 0.1
        elif A:  # the keys are the signs' own vectors seen along random directions (a different view for each head) and stay; the queries start at zero and learn
            dk = int(field_attention_dim)
            self.aq = np.zeros((A, n, dk))
            self.ak = np.stack([self.fvec @ (arng.standard_normal((self.fvec.shape[1], dk)) / np.sqrt(dk)) for _ in range(A)])
        else:
            self.aq, self.ak = np.zeros((1, 1, 1)), np.zeros((1, 1, 1))
        self.ab = np.zeros((A, int(field_attention_window))) if A else np.zeros((1, 1))  # and a learned weight for each distance back
        self.fw = np.zeros((max(tree["nodes"], 1) if len(self.fdec) else 1, (len(self.fdec) + A) * self.fvec.shape[1] if len(self.fdec) else 1), np.float32)  # the readouts' weights, in single precision
        self.fgw = np.zeros((self.fw.shape[0] * G, self.fw.shape[1]) if G else (1, 1), np.float32)
        gain = bool(field_sign_gain) and len(self.fdec) > 0
        self.fwm = np.zeros(self.fw.shape if gain else (1, 1), np.float32)  # with field_sign_gain: a third readout and a gain vector for each sign
        self.fgh = np.ones((n, self.fw.shape[1]) if gain else (1, 1), np.float32)
        self.fgh2 = np.ones((n, self.fw.shape[1]) if (gain and int(field_sign_gain) >= 2) else (1, 1), np.float32)  # field_sign_gain=2: a gain vector for the sign before the last as well
        self.fvs = np.ascontiguousarray(np.tile(self.fvec, (1, len(self.fdec)))) if (field_scale_vectors and len(self.fdec)) else np.zeros((1, 1))  # with field_scale_vectors: a vector for each sign at each time scale, all starting from the sign's one vector
        self.fpv = np.zeros(((1 << int(field_pairs)), self.fvec.shape[1]) if (field_pairs and len(self.fdec)) else (1, 1))  # with field_pairs: a meaning vector for each pair of signs, hashed, learned from nothing
        self.ftv = np.zeros(((1 << int(field_triples)), self.fvec.shape[1]) if (field_triples and len(self.fdec)) else (1, 1))  # with field_triples: the same for runs of three
        self.fwv = np.zeros(((1 << int(field_words)), self.fvec.shape[1]) if (field_words and len(self.fdec)) else (1, 1))  # with field_words: the same for finished words (runs of letters)
        TK = int(field_topics) if len(self.fdec) else 0  # with field_topics: the shares' readings of the field (small and random, so that the topics differ), their constants, and each topic's term for every question
        self.tg = np.random.default_rng(int(field_topic_seed)).standard_normal((TK, self.fw.shape[1])) * 0.5 if TK else np.zeros((1, 1))
        self.tb = np.zeros(max(TK, 1))
        self.ta = np.zeros((max(tree["nodes"], 1), TK) if TK else (1, 1))
        HH = int(field_hidden) if len(self.fdec) else 0  # with field_hidden: the hidden units' readings of the field (random, of unit size over the field's blocks), their constants, and every question's reading of the units
        blocks = self.fw.shape[1] // max(self.fvec.shape[1], 1)
        self.hw = np.random.default_rng(int(field_hidden_seed)).standard_normal((HH, self.fw.shape[1])) / np.sqrt(max(blocks, 1)) if HH else np.zeros((1, 1))
        self.hb = np.zeros(max(HH, 1))
        self.hv = np.zeros((max(tree["nodes"], 1), HH) if HH else (1, 1), np.float32)
        self.par[30] = round((field_rate * blocks / (0.5 * HH) if field_hidden_rate is None else field_hidden_rate) * 1e6) if HH else 0  # by default the questions' step on the hidden units is the field's, scaled by the sizes of the two inputs
        if meaning_vectors is None:
            self.mvecs, self.mplanes = np.zeros((1, 1)), np.zeros((1, 1))
        else:  # the signs' vectors, each of length one, and hyperplanes drawn once
            v = np.asarray(meaning_vectors, np.float64)
            if len(v) != n:
                raise ValueError("meaning_vectors gives a vector for each sign")
            self.mvecs = np.ascontiguousarray(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
            self.mplanes = np.random.default_rng(20261201).standard_normal((int(meaning_bits), v.shape[1]))
        self.mvec, self.mstate = np.zeros(self.mvecs.shape[1]), np.zeros(2, np.int64)
        self.wcell = np.zeros((1 << bag_bits) if bag_words else 2, np.uint32)
        self.ww_prev, self.ww_own = np.ones((limit + 1) ** 2), np.zeros((limit + 1) ** 2)
        self.bfam = np.zeros(1, np.int64) if bag_family is None else np.ascontiguousarray(bag_family, np.int64)
        if bag_family is not None and (len(self.bfam) != n or not bag):
            raise ValueError("bag_family gives a family for each sign, and needs bag > 0")
        self.fcell = np.zeros((1 << bag_bits) if bag_family is not None else 2, np.uint32)
        self.wf_prev, self.wf_own = np.ones((limit + 1) ** 2), np.zeros((limit + 1) ** 2)
        self.bag = int(bag)
        self.bcell = np.zeros((1 << bag_bits) if bag else 2, np.uint32)
        self.wb_prev, self.wb_own = np.ones((limit + 1) ** 2), np.zeros((limit + 1) ** 2)
        self.rtab, self.rworth = np.zeros((len(self.runs), (1 << run_bits) if len(self.runs) else 1), np.uint32), np.full((len(self.runs), 8), 0.75)
        if not allocate:
            return
        S, NI, nodes, NC = (limit + 1) ** 2, V + 3 + len(self.runs) + (4 if bag else 0) + (4 if (bag and bag_family is not None) else 0) + (4 if bag_words else 0) + (1 if len(self.fdec) else 0) + (1 if (int(field_topics) and len(self.fdec)) else 0), tree["nodes"], int(chain.sum())
        self.cell = np.zeros(int(self.start[V]), np.uint32)
        self.w_prev, self.w_own = np.ones((V, S)), np.zeros((V, S))
        self.base, self.base_n, self.match_worth = np.full(nodes, 0.5), np.zeros(nodes), np.full(MB, 0.75)
        self.Wa, self.Wb, self.Wc = np.full((nodes, NI), first), np.full(((NC + 1) * MB, NI), first), np.full((1024, NI), first)
        self.U = np.full(((NC + 1) * MB, 3), 1.0 / 3)
        ramp = 1.0 / (1.0 + np.exp(-(np.arange(RB) - 16) * 0.5))
        self.Ra, self.Rb = np.tile(ramp, (nodes, 1)), np.tile(ramp, (1 << 18, 1))
        self.mtab = np.full(1 << 22, -1, np.int64)
        self.si, self.su = np.array([-1, 0, 0, 0, 0], np.int64), np.zeros(4, np.uint64)
        recent = [-c for c in auxc.ravel() if -100 < c < 0]
        words = [-c - 100 for c in auxc.ravel() if -200 < c <= -100]
        self.cur, self.curw = np.zeros(max(max(recent, default=0), int(bag)), np.int64), np.zeros(max(max(words, default=0), int(bag_words)), np.uint64)
        self.curp = np.full(len(self.cur), -1, np.int64)  # the passage in which each of these content signs was last met
        self.last_member = np.full(len(self.tracked), -1, np.int64)

    def _go(self, ids, begin, end, write_from, rnd, temperature, aux, learn):
        t, tb = self.tree, self.table
        aux = np.zeros((1, 1), np.int64) if aux is None else np.ascontiguousarray(aux, np.int64)
        return _run(ids, begin, end, write_from, rnd, temperature, aux, t["node"], t["bit"], t["length"], t["nodes"], t["child"], t["root"], tb["offs"], tb["pref"], tb["wordk"], tb["chain"], tb["auxc"],
                    self.vbits, self.start, self.anchor, self.letter, self.content, self.par, self.cell, self.w_prev, self.w_own, self.base, self.base_n, self.match_worth,
                    self.Wa, self.Wb, self.Wc, self.U, self.Ra, self.Rb, self.mtab, self.si, self.su, self.cur, self.curw, self.tracked, self.last_member, self.runs, self.rtab, self.rworth, self.trie, self.bcell, self.wb_prev, self.wb_own, self.curp, self.bfam, self.fcell, self.wf_prev, self.wf_own, self.wcell, self.ww_prev, self.ww_own, self.mvecs, self.mplanes, self.mvec, self.mstate, self.fvec, self.fdec, self.fstate, self.fw, self.fkind, self.fgw, self.fwm, self.fgh, self.fpv, self.ftv, self.fwv, self.fgh2, self.fvs, self.aq, self.ak, self.ab, self.tg, self.tb, self.ta, self.hw, self.hb, self.hv, self.like, learn)

    def read(self, ids, begin=0, end=None, aux=None, learn=True):
        """Bits for the signs ids[begin:end], each predicted from what came before it; with `learn`, learned from afterwards.
        To go on with the same text later, pass the same array (or a longer one that begins with it) and the next `begin`."""
        ids = np.ascontiguousarray(ids, np.int64)
        return self._go(ids, begin, len(ids) if end is None else end, len(ids) + 1, np.zeros((1, 1)), 1.0, aux, learn)

    def write(self, ids, n, temperature=1.0, seed=0, learn=False):
        """The next `n` signs after `ids` (which it must have read up to its end), drawn question by question."""
        ids = np.ascontiguousarray(ids, np.int64)
        out = np.concatenate([ids, np.zeros(n, np.int64)])
        keep = [a.copy() for a in (self.si, self.su, self.cur, self.curw, self.last_member, self.mtab, self.curp, self.mvec, self.mstate, self.fstate)] if not learn else None
        self._go(out, len(ids), len(out), len(ids), np.random.default_rng(seed).random((n, MAXD)), float(temperature), None, learn)
        if keep is not None:  # the page it wrote is not part of what it has read
            self.si[:], self.su[:], self.cur[:], self.curw[:], self.last_member[:], self.mtab[:], self.curp[:], self.mvec[:], self.mstate[:], self.fstate[:] = keep
        return out[len(ids):]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for k in self.STATE:
            np.save(folder / f"{k}.npy", getattr(self, k))
        np.savez_compressed(folder / "shape.npz", letter=self.letter, content=self.content, tracked=self.tracked, like=self.like, mvecs=self.mvecs, mplanes=self.mplanes, fvec=self.fvec, fdec=self.fdec, fkind=self.fkind, **{f"tree_{k}": np.asarray(v) for k, v in self.tree.items()}, **{f"table_{k}": v for k, v in self.table.items()})
        (folder / "config.json").write_text(json.dumps(self.config, indent=1) + "\n")

    @classmethod
    def load(cls, folder, mmap=False):
        folder = Path(folder)
        z = np.load(folder / "shape.npz")
        tree = {k[5:]: (int(z[k]) if z[k].ndim == 0 else z[k]) for k in z.files if k.startswith("tree_")}
        table = {k[6:]: z[k] for k in z.files if k.startswith("table_")}
        m = cls(tree, table, letter=z["letter"], content=z["content"], trackers=z["tracked"] if "tracked" in z.files else None, like=z["like"] if "like" in z.files and z["like"].shape[1] > 1 else None, allocate=False, **json.loads((folder / "config.json").read_text()))
        m.last_member = np.full(len(m.tracked), -1, np.int64)  # absent from states saved before the model kept track of classes
        for k in cls.STATE:
            if (folder / f"{k}.npy").exists():
                setattr(m, k, np.load(folder / f"{k}.npy", mmap_mode=(mmap if isinstance(mmap, str) else "r+") if mmap else None))  # mmap="c": pages changed stay in memory, the files are never written
        if "fvec" in z.files and len(z["fdec"]):  # a model that keeps a field of its signs' vectors
            m.fvec, m.fdec = z["fvec"], z["fdec"]
            if "fkind" in z.files:
                m.fkind = z["fkind"]
        if "mvecs" in z.files and z["mvecs"].shape[0] > 1:  # a model that keeps the meaning of its passage
            m.mvecs, m.mplanes = z["mvecs"], z["mplanes"]
            m.par[17] = len(m.mplanes)
        if len(m.si) < 5:  # saved before the model knew where its passage began
            m.si = np.concatenate([m.si, np.zeros(5 - len(m.si), np.int64)])
        if len(m.bfam) > 1:  # a model whose signs speak for their families
            m.par[15] = 1
        if not hasattr(m, "curp"):  # absent from states saved before the passage's signs could be superposed
            m.curp = np.full(len(m.cur), -1, np.int64)
        return m


def run(ids, tree, table, letter=None, aux=None, learn_from=0, freeze_at=None, **settings):
    """Bits for every position of `ids` in one go: a new model reads it, learning from position `learn_from` up to `freeze_at`."""
    ids = np.ascontiguousarray(ids, np.int64)
    m = Mixer(tree, table, letter=letter, **settings)
    stops = [0, learn_from, len(ids) if freeze_at is None else freeze_at, len(ids)]
    parts = [m.read(ids, a, b, aux=aux, learn=k == 1) for k, (a, b) in enumerate(zip(stops, stops[1:])) if b > a]
    return np.concatenate(parts)


def content_signs(counts, common=200):
    """1 for every sign but the `common` most frequent: the signs that say what a page is about."""
    rank = np.empty(len(counts), np.int64)
    rank[np.argsort(-np.asarray(counts), kind="stable")] = np.arange(len(counts))
    return (rank >= common).astype(np.int64)


@njit(cache=True)
def recent_marks(marks, keep, gap=1):
    """For every position, the last `keep` different marks met at least `gap` places back (0 where there are none yet).
    marks: for every position a positive number for a sign that says what the page is about, 0 for the rest."""
    T = len(marks)
    out = np.zeros((T, keep), np.int64)
    cur = np.zeros(keep, np.int64)
    for t in range(T):
        u = t - gap
        if u >= 0 and marks[u] > 0:
            m = marks[u]
            k = keep - 1
            for i in range(keep):
                if cur[i] == m:
                    k = i
                    break
            for i in range(k, 0, -1):
                cur[i] = cur[i - 1]
            cur[0] = m
        for i in range(keep):
            out[t, i] = cur[i]
    return out


def letters_of(vocab):
    """For the word views: a number for each sign that is a letter, the same for its capital and small forms."""
    seen, out = {}, np.zeros(len(vocab), np.int64)
    for i, c in enumerate(vocab):
        if len(c) == 1 and (c.isalpha() or c == "'"):
            out[i] = seen.setdefault(c.lower(), len(seen) + 1)
    return out


CHINESE = dict(views=dict(orders=(1, 2, 3, 4, 5), skips=[(2,), (3,), (2, 3), (1, 3)], recent=8, recent_with_last=8, page=[(0, ()), (0, (1,)), (0, (1, 2))], stretch=[(0, ()), (0, (1,)), (0, (1, 2))]),
               model=dict(high=2, match_min=4, stretch_len=4096))
ENGLISH = dict(views=dict(orders=tuple(range(1, 9)), skips=[(2,), (3,), (2, 3), (1, 3), (1, 2, 4)], words=(1, 2, 3), page=[(0, ()), (0, (1,)), (1, ())], stretch=[(0, ()), (0, (1,)), (1, ())]),
               model=dict(high=0, match_min=8, stretch_len=4096))


def learn(text, script="chinese", bits=22, structure=False, log=print):
    """A model that has read `text` once, with characters as signs. Returns (model, vocabulary, the signs it read, their bits).
    structure: the model first finds, by counting on the first million signs, which classes of signs to keep track of."""
    import time

    vocab = ["<new>"] + sorted(set(text))
    index = {c: i for i, c in enumerate(vocab)}
    ids = np.array([index[c] for c in text], np.int64)
    counts = np.bincount(ids, minlength=len(vocab))
    S = CHINESE if script == "chinese" else ENGLISH
    t0 = time.process_time()
    tree = tree_by_likeness(counts, neighbour_vectors(ids, len(vocab)))
    found = None
    if structure:
        from ilm.structure import find_trackers

        found = find_trackers(ids[: 1 << 20], tree, counts)
        for key in ("since", "after"):
            for c in found[key]:
                log(f"keeps track of ({key}): " + " ".join(repr(vocab[i]) for i in sorted(c["members"], key=lambda i: -counts[i])[:8]))
    table = views(**S["views"], since=len(found["since"]) if found else 0, after=len(found["after"]) if found else 0)
    m = Mixer(tree, table, letter=letters_of(vocab) if script == "english" else None, content=content_signs(counts) if script == "chinese" else None, trackers=found,
              page_sign=index.get("\n", -1), bits=bits, **S["model"])
    got = m.read(ids)
    log(f"read {len(ids):,} characters once: {got.sum() / len(ids):.3f} bits per character while learning, the last tenth {got[-len(ids) // 10:].mean():.3f}; {time.process_time() - t0:.0f} CPU-seconds")
    return m, vocab, ids, got


def main():
    import argparse

    ap = argparse.ArgumentParser(description="A model of the next character that learns while it reads.")
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("learn")
    a.add_argument("text")
    a.add_argument("--out", required=True)
    a.add_argument("--script", choices=("chinese", "english"), default="chinese")
    a.add_argument("--bits", type=int, default=22)
    a.add_argument("--structure", action="store_true", help="let the model find which classes of signs to keep track of (sentence structure)")
    a = sub.add_parser("score")
    a.add_argument("model")
    a.add_argument("text")
    a.add_argument("--frozen", action="store_true")
    a = sub.add_parser("write")
    a.add_argument("model")
    a.add_argument("prompt")
    a.add_argument("-n", type=int, default=200)
    a.add_argument("--temperature", type=float, default=0.8)
    a.add_argument("--seed", type=int, default=0)
    o = ap.parse_args()
    if o.what == "learn":
        m, vocab, ids, _ = learn(Path(o.text).read_text(encoding="utf-8"), o.script, o.bits, o.structure)
        m.save(o.out)
        np.save(Path(o.out) / "read.npy", ids.astype(np.int32))
        (Path(o.out) / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
        return
    folder = Path(o.model)
    m = Mixer.load(folder)
    vocab = json.loads((folder / "vocab.json").read_text())
    index = {c: i for i, c in enumerate(vocab)}
    read = np.load(folder / "read.npy").astype(np.int64)
    new = (Path(o.text).read_text(encoding="utf-8") if o.what == "score" else o.prompt)
    ids = np.concatenate([read, np.array([index.get(c, 0) for c in new], np.int64)])
    got = m.read(ids, len(read), learn=o.what == "score" and not o.frozen)
    if o.what == "score":
        print(json.dumps(dict(characters=len(new), bits_per_character=float(got.sum() / max(len(new), 1)), unknown_characters=int(sum(c not in index for c in new)), learned_while_reading=not o.frozen)))
    else:
        print(new + "".join(vocab[i] for i in m.write(ids, o.n, temperature=o.temperature, seed=o.seed)))


if __name__ == "__main__":
    main()
