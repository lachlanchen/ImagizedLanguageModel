"""Where a sentence stands: marks of structure for the view mixer, found by the learner or given by hand.

The mixer's ordinary views see the last few signs and the passage. They do not see the state of the
sentence: how long the clause has run, what was said at its start, what is open. Such state can be kept
by simple trackers, and counted on like any other context.

`find_trackers` is told nothing about any script. The mixer's own code by company (its tree) groups
signs that keep the same company, and every branch of the tree is a candidate class. For a class A two
marks can be kept while reading: how many signs since the last member of A, and the sign that followed
that member. A class is worth tracking if its mark helps to foresee the kind of the next sign, measured
by counting on one half of a sample and scoring on the other.

`hand_marks` is the version for comparison in which the classes are given: sentence ends, pauses,
opening and closing signs.

Both return marks for every position (to pass as `aux` to `Mixer.read`) and the views over them (to pass
as `aux` to `mixer.views`).
"""

import numpy as np

END, PAUSE = "。！？!?\n", "，,、；;：:"
OPEN, CLOSE = "（([【《“‘{「『", "）)]】》”’}」』"
TOGGLE = ('"', "**", "`", "'", "*", "$")


def branches(tree, depth):
    """For every sign, the branch of the tree it is in after `depth` questions (signs with shorter paths are their own branch)."""
    n = len(tree["length"])
    d = min(depth, tree["node"].shape[1] - 1)
    return np.where(tree["length"] > depth, tree["node"][:, d], tree["nodes"] + np.arange(n))


def since_and_after(ids, member):
    """For every position: signs since the last member before it (large if none yet), and the sign after that member plus one (0 if none or not yet read)."""
    T = len(ids)
    at = np.flatnonzero(member[ids])
    k = np.searchsorted(at, np.arange(T), side="left") - 1  # the last member strictly before the position
    has = k >= 0
    last = np.where(has, at[np.maximum(k, 0)], 0) if len(at) else np.zeros(T, np.int64)
    since = np.where(has, np.arange(T) - last - 1, 1 << 20)
    after = np.where(has & (since >= 1), ids[np.minimum(last + 1, T - 1)] + 1, 0)
    return since, after


def bucket(n):
    """0 to 5 as they are, then two buckets to each doubling."""
    n = np.asarray(n, np.int64)
    return np.where(n < 6, n, 6 + np.minimum((np.log2(np.maximum(n, 6) - 4) * 2).astype(np.int64), 9))


def saved_bits(y, base, mark, n_y, alpha=0.5):
    """Bits per sign saved in foreseeing y by knowing `mark` as well as `base`: counted on the even places, scored on the odd."""
    def cost(ctx):
        _, c = np.unique(ctx, return_inverse=True)
        n_c = int(c.max()) + 1
        a, b = slice(0, None, 2), slice(1, None, 2)
        N = np.bincount(c[a] * n_y + y[a], minlength=n_c * n_y).reshape(n_c, n_y).astype(np.float64)
        return float(-np.log2((N[c[b], y[b]] + alpha) / (N[c[b]].sum(1) + alpha * n_y)).mean())
    return cost(base) - cost(base * (int(mark.max()) + 1) + mark)


def find_trackers(sample, tree, counts, keep=6, kind_depth=4, depths=(1, 2, 3, 4, 5, 6, 7, 8), low=0.002, high=0.25):
    """The classes of signs most worth tracking, by counting alone. sample: a stretch of the training text.
    Returns {"since": [...], "after": [...]}: each entry a dict with the class's member signs and the bits its mark saved."""
    n = len(counts)
    _, kind = np.unique(branches(tree, kind_depth), return_inverse=True)
    n_kind = int(kind.max()) + 1
    share = np.asarray(counts, np.float64) / max(float(np.sum(counts)), 1.0)
    cand = {}
    for d in depths:
        b = branches(tree, d)
        for j in np.unique(b):
            member = b == j
            s = float(share[member].sum())
            if low <= s <= high:
                cand.setdefault(tuple(np.flatnonzero(member)), (d, s))
    y, base = kind[sample[1:]], kind[sample[:-1]]
    scored = []
    for members, (d, s) in cand.items():
        member = np.zeros(n, bool)
        member[list(members)] = True
        since, after = since_and_after(sample, member)
        scored.append(dict(members=np.array(members), depth=d, share=s, since=saved_bits(y, base, bucket(since[1:]), n_kind),
                           after=saved_bits(y, base, np.where(after[1:] > 0, kind[np.maximum(after[1:] - 1, 0)] + 1, 0), n_kind)))

    def best(key):
        out, used = [], np.zeros(n, bool)
        for c in sorted(scored, key=lambda c: -c[key]):
            m = np.zeros(n, bool)
            m[c["members"]] = True
            if c[key] <= 0 or (used & m).sum() > 0.5 * m.sum():  # of no use, or mostly inside a class already kept
                continue
            out.append(dict(members=c["members"], depth=c["depth"], share=c["share"], saved=c[key]))
            used |= m
            if len(out) == keep:
                break
        return out

    return dict(since=best("since"), after=best("after"), candidates=len(scored))


def tracker_marks(ids, trackers, n):
    """Marks for every position and the views over them: for a `since` class its count (alone, with the last sign) and
    which member it was (with the count); for an `after` class the sign that followed its last member (with the last sign)."""
    cols, views = [], []
    for c in trackers["since"]:
        m = np.zeros(n, bool)
        m[c["members"]] = True
        since, _ = since_and_after(ids, m)
        at = np.flatnonzero(m[ids])
        k = np.searchsorted(at, np.arange(len(ids)), side="left") - 1
        which = np.where(k >= 0, ids[at[np.maximum(k, 0)]] + 1, 0) if len(at) else np.zeros(len(ids), np.int64)
        j = len(cols)
        cols += [bucket(since), which]
        views += [((j,), 0, ()), ((j,), 0, (1,)), ((j, j + 1), 0, ())]
    for c in trackers["after"]:
        m = np.zeros(n, bool)
        m[c["members"]] = True
        _, after = since_and_after(ids, m)
        views.append(((len(cols),), 0, (1,)))
        cols.append(after)
    return (np.stack(cols, axis=1) if cols else np.zeros((len(ids), 1), np.int64)), views


def hand_marks(ids, strings, end=END, pause=PAUSE):
    """The same kind of marks with the classes given: for every position, from the signs before it, the signs since the
    sentence began and since the last pause (bucketed), what is open (the innermost opening sign, or a quote mark met an
    odd number of times in this line), the first sign of the sentence, the first sign of the clause, the last punctuation sign.
    strings: the text of every sign. end, pause: the characters that end a sentence and that mark a pause (for English add the full stop to `end`). Returns the marks and the views over them."""
    kind = np.zeros(len(strings), np.int8)  # 1 sentence end, 2 pause, 3 opener, 4 closer, 5 toggle
    which = np.zeros(len(strings), np.int64)
    for i, s in enumerate(strings):
        t = s.strip() or s
        if any(c in end for c in s):
            kind[i] = 1
        elif t and all(c in pause for c in t):
            kind[i] = 2
        elif t and t[-1] in OPEN:
            kind[i], which[i] = 3, OPEN.index(t[-1]) + 1
        elif t and t[0] in CLOSE:
            kind[i], which[i] = 4, CLOSE.index(t[0]) + 1
        elif t in TOGGLE:
            kind[i], which[i] = 5, 20 + TOGGLE.index(t)
    line_end = np.array(["\n" in s for s in strings])
    b = lambda v: int(bucket(v))
    T = len(ids)
    out = np.zeros((T, 6), np.int64)
    since_end, since_pause, first_s, first_c, last_p = 0, 0, 0, 0, 0
    stack, odd = [], set()
    for t in range(T):
        out[t] = (b(since_end), b(since_pause), (stack[-1] if stack else 0) + 100 * (max(odd) if odd else 0), first_s, first_c, last_p)
        s = ids[t]
        k = kind[s]
        if since_end == 0:
            first_s = s + 1
        if since_pause == 0:
            first_c = s + 1
        since_end += 1
        since_pause += 1
        if k == 1:
            since_end = since_pause = 0
            last_p = s + 1
            if line_end[s]:
                stack, odd = [], set()
        elif k == 2:
            since_pause = 0
            last_p = s + 1
        elif k == 3:
            stack = (stack + [int(which[s])])[-8:]
        elif k == 4:
            if stack and stack[-1] == which[s]:
                stack.pop()
            last_p = s + 1
        elif k == 5:
            odd.symmetric_difference_update({int(which[s])})
    views = [((0,), 0, ()), ((0,), 0, (1,)), ((1,), 0, ()), ((1,), 0, (1,)), ((0, 1), 0, ()), ((2,), 0, ()), ((2,), 0, (1,)), ((2, 1), 0, ()),
             ((3,), 0, (1,)), ((4,), 0, (1,)), ((5,), 0, (1,)), ((3, 4), 0, ()), ((5, 1), 0, ())]
    return out, views


def find_pairs(sample, counts, top=500, close=0.85, tolerance=0.2):
    """Pairs of signs of which the second closes the first, by counting alone: the two are about equally frequent, and among
    their occurrences they alternate (after an opener the next of the two is the closer, before a closer the last of the two
    was the opener) at least `close` of the time. Returns [(opener, closer, score), ...]."""
    counts = np.asarray(counts)
    frequent = np.argsort(-counts, kind="stable")[:top]
    where = {int(s): np.flatnonzero(sample == s) for s in frequent}
    out = []
    for i, a in enumerate(frequent):
        for b in frequent[i + 1 :]:
            a, b = int(a), int(b)
            pa, pb = where[a], where[b]
            if len(pa) < 20 or len(pb) < 20 or abs(len(pa) - len(pb)) > tolerance * max(len(pa), len(pb)):
                continue
            both = np.concatenate([pa, pb])
            order = np.argsort(both, kind="stable")
            is_b = (np.arange(len(both)) >= len(pa))[order]
            for first, second, flag in ((a, b, is_b), (b, a, ~is_b)):  # is `second` the closer of `first`?
                opens, closes = ~flag[:-1], flag[1:]
                after_open = float((opens & closes).sum() / max(opens.sum(), 1))  # after an opener, the next of the two is the closer
                before_close = float((opens & closes).sum() / max(closes.sum(), 1))  # before a closer, the last of the two was the opener
                starts_open = not flag[0]
                if after_open >= close and before_close >= close and starts_open:
                    out.append((first, second, min(after_open, before_close)))
    return sorted(out, key=lambda t: -t[2])


def find_toggles(sample, counts, line_end, top=500, even=0.85, least=30):
    """Signs that open and close with the same sign, by counting alone: in the lines that hold the sign at all, it stands an even
    number of times at least `even` of the time (and at least twice in most of them). Returns [(sign, share of even lines), ...]."""
    counts = np.asarray(counts)
    line = np.cumsum(sample == line_end)
    out = []
    for s in np.argsort(-counts, kind="stable")[:top]:
        s = int(s)
        if s == line_end:
            continue
        per = np.bincount(line[sample == s])
        per = per[per > 0]
        if len(per) >= least and float((per % 2 == 0).mean()) >= even:
            out.append((s, float((per % 2 == 0).mean())))
    return sorted(out, key=lambda t: -t[1])


def open_marks(ids, pairs, toggles, line_end, n):
    """What is open at every position, from the pairs and toggles found: the innermost opener not yet closed, and a toggle met
    an odd number of times in this line. One mark (0: nothing open) and the views over it: alone, with the last sign."""
    opener, closer, toggle = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for k, (a, b, _) in enumerate(pairs):
        if opener[a] == 0 and closer[b] == 0:
            opener[a], closer[b] = k + 1, k + 1
    for k, (s, _) in enumerate(toggles):
        if opener[s] == 0 and closer[s] == 0:
            toggle[s] = k + 1
    out = np.zeros(len(ids), np.int64)
    stack, odd = [], set()
    for t in range(len(ids)):
        out[t] = (stack[-1] if stack else 0) + 1000 * (max(odd) if odd else 0)
        s = ids[t]
        if s == line_end:
            stack, odd = [], set()
        elif opener[s]:
            stack = (stack + [int(opener[s])])[-8:]
        elif closer[s]:
            if stack and stack[-1] == closer[s]:
                stack.pop()
        elif toggle[s]:
            odd.symmetric_difference_update({int(toggle[s])})
    return out
