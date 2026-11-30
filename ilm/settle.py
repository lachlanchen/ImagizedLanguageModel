"""Getting used to a page.

A page is written in one face or one hand, so the same form is the same sign
wherever it occurs. After a first reading, every distinct form on the page is given
the sign that the whole page supports:

    evidence(form, sign) = shape(form, sign) + log rate(sign)
                         + sum over the form's occurrences of
                             [ log p(sign | what comes before) - log rate(sign)      (E45)
                             + log p(what comes after | what comes before, sign) ]   (both sides)

where rate(sign) is the reader's own average probability of the sign over the page.
With `open_candidates` the signs considered for a form are not only the ones the eye
proposes: they are the ones that shape and the text before each occurrence together
make most likely, out of every sign (a letter drawn in a way the reader has never
seen is found by where it stands).
"""

import numpy as np

BOS_SHIFT = 2  # ids are shifted by 2 in the count memory; 1 is the start symbol
UNKNOWN = -2  # a position not yet read: it becomes the memory's padding symbol, which no stored context contains


def right_log_probs(mem, eps, n_vocab, hist, t, C):
    """For positions t (N,) and candidate signs C (N, k): the log-probability of the
    next three symbols of `hist` when the symbol at t is each candidate. Count memory
    of order four with the floor eps; symbols past the end of the page are left out."""
    N, k = C.shape
    T = len(hist)
    out = np.zeros((N, k))
    H = lambda pos: np.where(pos >= 0, hist[np.clip(pos, 0, T - 1)] + BOS_SHIFT, 1)  # before the page: start symbol
    for d in (1, 2, 3):
        ok = np.flatnonzero(t + d < T)
        if not len(ok):
            continue
        tt, cc = t[ok], C[ok] + BOS_SHIFT
        cols = []
        for back in (3, 2, 1):  # the three symbols before position tt + d
            pos = tt + d - back
            cols.append(cc if back == d else np.repeat(H(pos)[:, None], k, 1))
        ctx = np.stack(cols, -1).reshape(-1, 3)
        y = np.repeat(hist[tt + d] + BOS_SHIFT, k)
        p = mem.prob(ctx, y)
        out[ok] += np.log((1 - eps) * p + eps / n_vocab).reshape(len(ok), k)
    return out


def context_weights(hist, inst, span=3):
    """For every position showing a form: one over the number of positions where the
    same form stands between the same `span` symbols on each side. A phrase that the
    page repeats is one piece of evidence about its forms, however often it comes."""
    T = len(hist)
    t = np.flatnonzero(inst >= 0)
    cols = [inst[t]]
    for d in range(-span, span + 1):
        if d:
            pos = t + d
            cols.append(np.where((pos >= 0) & (pos < T), hist[np.clip(pos, 0, T - 1)], -1))
    _, inverse, counts = np.unique(np.stack(cols, 1), axis=0, return_inverse=True, return_counts=True)
    w = np.zeros(T)
    w[t] = 1.0 / counts[inverse.reshape(-1)]
    return w


def one_sign_per_form(K, ev):
    """No two different forms on a page are read as the same sign. Forms choose in
    order of how sure they are (the gap between their best and second-best sign);
    each takes its best sign not yet taken. K, ev: (forms, k) candidates and evidence."""
    order = np.argsort(-ev, axis=1)
    top = np.take_along_axis(ev, order[:, :2], 1)
    taken, choice = set(), np.zeros(len(K), np.int64)
    for f in np.argsort(-(top[:, 0] - top[:, 1]), kind="stable"):
        for j in order[f]:
            if int(K[f, j]) not in taken:
                break
        else:
            j = order[f, 0]
        choice[f] = K[f, j]
        taken.add(int(K[f, j]))
    return choice


def sweep(hist, inst, left, n_vocab, cand=None, shape=None, full_shape=None, right=None, k=16, once=False, rate_once=True, injective=False, sure=False):
    """One round. hist: (T,) the page as read; inst: (T,) the form at each position
    (-1 where the symbol is known). left(hist) yields (positions, P): the reader's
    distribution over all signs at those positions given what comes before.
    Either cand, shape (forms, k): the eye's candidates and their shape scores, or
    full_shape (forms, n_vocab): shape scores for every sign (open candidates).
    right(hist, t, C): log-probability of what follows (None: left side only).
    once: every distinct context of a form counts once (`context_weights`).
    Symbols of hist equal to UNKNOWN are not yet read: the count memory backs off past them.
    Returns the new reading and the sign chosen for each form (with sure=True also
    the gap between each form's best and second-best evidence)."""
    forms = np.unique(inst[inst >= 0])
    idx = -np.ones(int(inst.max()) + 1, np.int64)
    idx[forms] = np.arange(len(forms))
    opened = full_shape is not None
    rate, total = np.zeros(n_vocab), 0
    acc = np.zeros((len(forms), n_vocab if opened else cand.shape[1]), np.float32 if opened else np.float64)
    count = np.zeros(len(forms))
    w = context_weights(hist, inst) if once else np.ones(len(hist))
    for pos, P in left(hist):
        f = idx[inst[pos]]
        rate += P.sum(0, dtype=np.float64)
        total += len(pos)
        L = np.log(np.maximum(P, 1e-30))
        np.add.at(acc, f, (L if opened else L[np.arange(len(pos))[:, None], cand[inst[pos]]]) * w[pos][:, None].astype(acc.dtype))
        np.add.at(count, f, w[pos])
    log_rate = np.log(np.maximum(rate / max(total, 1), 1e-30))
    if opened:
        one_sided = full_shape[forms] + acc + (((1 - count)[:, None] * log_rate[None]).astype(np.float32) if rate_once else 0)
        K = np.argpartition(-one_sided, k - 1, axis=1)[:, :k]
        ev = np.take_along_axis(one_sided, K, 1).astype(np.float64)
    else:
        K = cand[forms]
        ev = shape[forms] + acc + ((1 - count)[:, None] * log_rate[K] if rate_once else 0)
    if right is not None:
        t = np.flatnonzero(inst >= 0)
        f = idx[inst[t]]
        R = np.zeros_like(ev)
        np.add.at(R, f, right(hist, t, K[f]) * w[t][:, None])
        ev = ev + R
    choice = one_sign_per_form(K, ev) if injective else K[np.arange(len(forms)), ev.argmax(1)]
    new = hist.copy()
    shown = inst >= 0
    new[shown] = choice[idx[inst[shown]]]
    by_form = -np.ones(len(idx), np.int64)
    by_form[forms] = choice
    if sure:
        top = -np.sort(-ev, axis=1)[:, :2]
        gap = np.full(len(idx), -np.inf)
        gap[forms] = top[:, 0] - top[:, 1]
        return new, by_form, gap
    return new, by_form


def page_log_prob(mem, eps, n_vocab, hist, inst, by_form_shape):
    """The joint score of a reading: the shape score of the sign chosen for each
    form, once, plus the log-probability of the page as read under the count memory
    of order four. by_form_shape: (forms,) shape score of each form's chosen sign
    (0 for forms not on the page)."""
    T = len(hist)
    S = np.concatenate([np.ones(3, np.int64), hist + BOS_SHIFT])
    ctx = np.stack([S[0:T], S[1 : T + 1], S[2 : T + 2]], 1)
    lp = np.log((1 - eps) * mem.prob(ctx, S[3:]) + eps / n_vocab)
    return float(lp[1:].sum() + by_form_shape[np.unique(inst[inst >= 0])].sum())


def settle(first, inst, left, n_vocab, full_shape, right, joint, rounds=3, k=16, both=True, once=True, opened=True, injective=True, cand=None, shape=None):
    """Getting used to a page, in full. Each round re-reads every form from its
    contexts on both sides, each distinct context once, any sign allowed, no two
    forms the same sign. A round is kept only if it makes the page as read more
    probable (`joint`: reading -> shape score plus log-probability of the text). If
    the very first round fails that check, the first reading was too poor for its
    contexts to be trusted, and one round is tried that re-reads every form by the
    page's probability itself (the base rate counted at every context), which leans
    on common signs. Returns the reading and what was done in each round.
    both, once, opened, injective: the four parts, each removable (with opened=False
    the candidates are cand and their scores shape, as in `sweep`)."""
    kw = dict(right=right if both else None, k=k, once=once, injective=injective)
    kw.update(dict(full_shape=full_shape) if opened else dict(cand=cand, shape=shape))
    h, j, done = first, joint(first), []
    for _ in range(rounds):
        c, _ = sweep(h, inst, left, n_vocab, **kw)
        jc, how = joint(c), "contexts"
        if jc <= j and not done:
            c, _ = sweep(h, inst, left, n_vocab, rate_once=False, **kw)
            jc, how = joint(c), "page probability"
        if jc <= j:
            done.append("stopped")
            break
        h, j = c, jc
        done.append(how)
    return h, done


def joint_score(mem, eps, n_vocab, inst, full_shape):
    """reading -> the shape score of each form's sign, once, plus the log-probability
    of the page as read under the count memory of order four."""
    t = np.flatnonzero(inst >= 0)

    def joint(hist):
        sign = np.zeros(full_shape.shape[0], np.int64)
        sign[inst[t]] = hist[t]
        return page_log_prob(mem, eps, n_vocab, hist, inst, full_shape[np.arange(full_shape.shape[0]), sign])

    return joint


def kn_left(mem, eps, n_vocab, inst, chunk=4096):
    """left(hist) for `sweep` from the count memory of order four alone: the
    distribution over all signs at every position showing a form, given the three
    symbols before it. Symbols equal to UNKNOWN make the memory back off."""
    from ilm.visual_lm.zh_hybrid import dense_kn

    t = np.flatnonzero(inst >= 0)

    def left(hist):
        for a in range(0, len(t), chunk):
            pos = t[a : a + chunk]
            ctx = np.stack([np.where(pos - b >= 0, hist[np.maximum(pos - b, 0)] + BOS_SHIFT, 1) for b in (3, 2, 1)], 1)
            P = dense_kn(mem, ctx, n_vocab)
            P *= np.float32(1 - eps)
            P += np.float32(eps / n_vocab)
            yield pos, P

    return left


def surest_first(first, inst, left, n_vocab, full_shape, right, shares=(0.25, 0.5, 0.75, 1.0), k=16):
    """Working a page out from what is certain (E52). Nothing the eye read is trusted
    at the start: every position showing a form is treated as unknown when contexts
    are read, so the evidence for a form comes from the known symbols around its
    occurrences (the count memory backs off past an unknown symbol). The forms are
    then given their signs a share at a time, the surest first; each share is decided
    with the earlier ones read and the rest still unknown. left: as `kn_left`.
    Returns the reading once every form has its sign."""
    t = np.flatnonzero(inst >= 0)
    committed = np.zeros(int(inst.max()) + 1, bool)
    hist = first.copy()
    for share in shares:
        masked = hist.copy()
        masked[t[~committed[inst[t]]]] = UNKNOWN
        new, _, gap = sweep(masked, inst, left, n_vocab, full_shape=full_shape, right=right, k=k, once=True, injective=True, sure=True)
        forms = np.flatnonzero(np.isfinite(gap))
        order = forms[np.argsort(-gap[forms], kind="stable")]
        committed[:] = False
        committed[order[: max(1, int(round(share * len(forms))))]] = True
        hist = first.copy()
        keep = t[committed[inst[t]]]
        hist[keep] = new[keep]
    return hist


def work_out(first, inst, left, left_unknown, n_vocab, full_shape, right, joint, rounds=3, k=16):
    """Two ways of working a page out, and the page's own judgment between them
    (E52). One trusts the first reading and lets the page decide (`settle`). The
    other trusts nothing the eye read, commits the surest forms first
    (`surest_first`), and then lets the page decide. The first is right when the eye
    reads most of the page; the second when it reads little of it and part of the
    page is known. The reading under which the page is more probable is kept.
    left: the reader's distributions for `settle`; left_unknown: as `kn_left`.
    Returns the reading and a note of which way was kept."""
    a, done_a = settle(first, inst, left, n_vocab, full_shape, right, joint, rounds=rounds, k=k)
    b0 = surest_first(first, inst, left_unknown, n_vocab, full_shape, right, k=k)
    b, done_b = settle(b0, inst, left, n_vocab, full_shape, right, joint, rounds=rounds, k=k)
    ja, jb = joint(a), joint(b)
    return (b, dict(kept="surest first", rounds=done_b, joint=[ja, jb])) if jb > ja else (a, dict(kept="first reading", rounds=done_a, joint=[ja, jb]))
