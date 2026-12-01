"""Reading a line that is not cut into cells (development; experiment E53).

A line of print is columns of ink. Runs of inked columns are *atoms*; a sign is one
atom or a few neighbouring ones. The reader looks at every candidate piece with the
eye, in the frame of the line (so a comma and an apostrophe differ by where they sit),
and chooses the cut and the signs together: the best total of shape, weighted by ink
so that cutting a piece in two adds no credit (`Line.ink_weighted_bound`), plus the
log-probability of the text under the count memory. Wide gaps are spaces.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL, UP, DOWN = 32, 23, 9  # a cell is 32 rows: 23 above the baseline, 9 below


def render_line(text, font, pad=3):
    """A line of text as ink (uint8, CELL rows), drawn by the font's own spacing, with the baseline at row UP."""
    width = int(np.ceil(font.getlength(text))) + 2 * pad + 8
    im = Image.new("L", (width, CELL), 0)
    ImageDraw.Draw(im).text((pad, UP), text, font=font, fill=255, anchor="ls")
    return np.asarray(im)


def prototype_cells(vocab, font):
    """Each character alone, in the frame of the line: baseline at row UP, centred sideways."""
    out = np.zeros((len(vocab), CELL, CELL), np.uint8)
    for i, c in enumerate(vocab):
        if len(c) != 1 or not c.strip():
            continue
        im = Image.new("L", (3 * CELL, CELL), 0)
        ImageDraw.Draw(im).text((CELL, UP), c, font=font, fill=255, anchor="ls")
        a = np.asarray(im)
        out[i] = centred(a)
    return out


def centred(piece):
    """A piece of a line (CELL rows, any width) centred sideways on its ink in a CELL x CELL cell; wider pieces are squeezed."""
    cols = np.flatnonzero(piece.max(0) > 0)
    if not len(cols):
        return np.zeros((CELL, CELL), np.uint8)
    piece = piece[:, cols[0] : cols[-1] + 1]
    w = piece.shape[1]
    if w > CELL:
        piece = np.asarray(Image.fromarray(piece).resize((CELL, CELL), Image.BILINEAR))
        w = CELL
    out = np.zeros((CELL, CELL), np.uint8)
    x0 = (CELL - w) // 2
    out[:, x0 : x0 + w] = piece
    return out


def atoms(line, threshold=24, wide=13, depth=0.45, always=False):
    """Runs of inked columns: (start, end) pairs, end exclusive. A run wider than
    `wide` columns is also cut where its ink thins out: at each lowest point of its
    column profile that is below `depth` times the profile's mean in the run (letters
    that touch are joined by little ink). With always=True a wide run that has no such
    point is still cut once, at its thinnest column."""
    on = line.max(0) > threshold
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    out = []
    profile = (line > threshold).sum(0).astype(np.float64)
    for a, b in zip(edges[::2], edges[1::2]):
        a, b = int(a), int(b)
        cuts = []
        if b - a > wide:
            p = profile[a:b]
            low = depth * p.mean()
            for x in range(3, len(p) - 3):
                if p[x] <= low and p[x] <= p[x - 1] and p[x] < p[x + 1] and (not cuts or x - cuts[-1] >= 4):
                    cuts.append(x)
            if always and not cuts:  # E54: a wide run with no thin place is still offered one cut, at its thinnest column; shape and sense decide whether to take it
                cuts.append(3 + int(np.argmin(p[3 : len(p) - 3])))
        pos = [a] + [a + x + 1 for x in cuts] + [b]
        out += [(pos[t], pos[t + 1]) for t in range(len(pos) - 1)]
    return out


def gaps_of(line, ink_mean=1.0, dirt=0.0):
    """The widths of the gaps between a line's runs of ink. With dirt > 0 (E56) the
    runs are taken whole (letters that touch have no gap, rather than a gap of nothing
    where a cut is offered) and runs with less than that share of an average
    character's ink are passed over as specks."""
    if not dirt:
        A = atoms(line)
    else:
        A = [(a, b) for a, b in atoms(line, wide=10 ** 9) if float(line[:, a:b].sum()) / 255.0 / ink_mean >= dirt]
    return [A[t + 1][0] - A[t][1] for t in range(len(A) - 1)]


def space_gap(gaps):
    """The gap width that separates words from letters: the cut between the two groups of gap widths (Otsu)."""
    g = np.sort(np.asarray(gaps, np.float64))
    if len(g) < 4:
        return np.inf
    best, cut = -1.0, np.inf
    for k in range(1, len(g)):
        a, b = g[:k], g[k:]
        if b[0] == a[-1]:
            continue
        v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if v > best:
            best, cut = v, (a[-1] + b[0]) / 2
    return cut


def space_gap_mixture(gaps, floor=0.5, rounds=50, cap=None):
    """The gap width that separates words from letters, from a mixture of two normal
    distributions fitted to the page's gap widths (EM, started from `space_gap`):
    the width at which a gap is as likely to be between words as between letters.
    Unlike the two-group cut, the mixture allows many letter gaps and few word gaps,
    and different spreads. cap: if given, gaps wider than that percentile of the gaps
    count as no wider (E56): a few stray gaps, far wider than any between words, would
    otherwise decide the cut. Words are parted by about one gap in six, so a cap at
    the 97th percentile leaves the word gaps as they are."""
    g = np.asarray(gaps, np.float64)
    if cap is not None and len(g):
        g = np.minimum(g, np.percentile(g, cap))
    cut = space_gap(g)
    if not np.isfinite(cut) or len(g) < 8:
        return cut
    r = (g > cut).astype(np.float64)
    for _ in range(rounds):
        w = np.array([1 - r.mean(), r.mean()]).clip(1e-6, 1)
        m = np.array([((1 - r) * g).sum() / max((1 - r).sum(), 1e-9), (r * g).sum() / max(r.sum(), 1e-9)])
        sd = np.array([np.sqrt(((1 - r) * (g - m[0]) ** 2).sum() / max((1 - r).sum(), 1e-9)), np.sqrt((r * (g - m[1]) ** 2).sum() / max(r.sum(), 1e-9))]).clip(floor, None)
        la = np.log(w[0]) - 0.5 * ((g - m[0]) / sd[0]) ** 2 - np.log(sd[0])
        lb = np.log(w[1]) - 0.5 * ((g - m[1]) / sd[1]) ** 2 - np.log(sd[1])
        r = 1 / (1 + np.exp(np.clip(la - lb, -50, 50)))
    if m[1] <= m[0]:
        return cut
    xs = np.arange(m[0], m[1], 0.25)
    la = np.log(w[0]) - 0.5 * ((xs - m[0]) / sd[0]) ** 2 - np.log(sd[0])
    lb = np.log(w[1]) - 0.5 * ((xs - m[1]) / sd[1]) ** 2 - np.log(sd[1])
    over = np.flatnonzero(lb >= la)
    return float(xs[over[0]]) if len(over) else cut


def gap_model(gaps, floor=0.75):
    """How wide the gaps between letters and between words are on this page: the two
    groups that `space_gap` separates, each as a normal distribution (spread at least
    `floor` columns), with their shares. Returns g -> (log-likelihood of a gap of
    width g between two letters of a word, the same between two words)."""
    g = np.asarray(gaps, np.float64)
    cut = space_gap(g)
    if not np.isfinite(cut):
        return lambda x: (0.0, -np.inf)
    a, b = g[g < cut], g[g > cut]
    pa, pb = len(a) / len(g), len(b) / len(g)
    sa, sb = max(float(a.std()), floor), max(float(b.std()), floor)
    ll = lambda x, m, sd, share: float(np.log(share) - 0.5 * ((x - m) / sd) ** 2 - np.log(sd))
    return lambda x: (ll(x, float(a.mean()), sa, pa), ll(x, float(b.mean()), sb, pb))


def upright(line, slant):
    """The line sheared back by its slant about the baseline (row UP), so that letters
    that lean over one another stand apart in columns."""
    if abs(slant) < 1e-3:
        return line
    import torch
    from torch.nn import functional as F

    h, w = line.shape
    pad = int(np.ceil(abs(slant) * h)) + 1
    x = torch.from_numpy(np.ascontiguousarray(line)).float()[None, None] / 255
    x = F.pad(x, (pad, pad))
    W = w + 2 * pad
    rows = torch.arange(h, dtype=torch.float32) + 0.5
    src = torch.arange(W, dtype=torch.float32)[None, :] + 0.5 + slant * (rows[:, None] - UP)
    grid = torch.stack([src * 2 / W - 1, (rows * 2 / h - 1)[:, None].expand(h, W)], -1)[None]
    y = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    return (y * 255).round().clamp(0, 255).numpy().astype(np.uint8)


def read_line(line, eye, known, mem, eps, n_vocab, space, weight, ink_mean, gap, max_atoms=4, max_width=40, k=8, beam=24, labels=None, always=False, margin=8.0, depth=0.45, dirt=0.0, words=None):
    """Read one line. Returns (signs, pieces): the signs in order (spaces included) and,
    for every sign that is not a space, the cell it was read from.
    weight: shape weight per unit of similarity; ink_mean: the ink of an average printed character.
    gap: the width above which a gap is a space, or a `gap_model`: then a gap's width is
    evidence, weighed with the sense of the text, and both readings of a gap are tried
    unless one is more likely by `margin` (E54).
    dirt: if positive, a run of ink with less than this share of an average character's
    ink may be left unread, as dirt on the page (E56). Ink left unread costs what the
    same ink read perfectly would have gained (`weight` times its share), so a speck is
    passed over for almost nothing and a full stop is not; the gap to the next letter
    is then measured from the last piece that was read.
    words: if given, the word layer helps the eye (the joined model of E57 inside the
    search): dict(index: word -> number, mem: the count memory over words, share: the
    share a of the letter route, vocab: the reader's characters). When a word is
    closed by a gap its probability by letters, P_l, is replaced by (1 - a) P_word +
    a P_l; a word the reader knows is thereby preferred to a string of letters that
    is none."""
    model = gap if callable(gap) else (lambda x, cut=gap: (0.0, -np.inf) if x <= cut else (-np.inf, 0.0))
    A = atoms(line, always=always, depth=depth)
    if not A:
        return [], []
    atom_ink = [float(line[:, a:b].sum()) / 255.0 / ink_mean for a, b in A]
    segs, cells = [], []
    for i in range(len(A)):
        for j in range(i, min(i + max_atoms, len(A))):
            if A[j][1] - A[i][0] > max_width:
                break
            if j > i and any(model(A[t + 1][0] - A[t][1])[0] < model(A[t + 1][0] - A[t][1])[1] - margin for t in range(i, j)):
                break  # a piece does not span what is clearly a space
            segs.append((i, j + 1))
            cells.append(centred(line[:, A[i][0] : A[j][1]]))
    cells = np.stack(cells)
    seen = eye.look(cells)
    if labels is None:
        S = eye.match(seen, known).numpy()
    else:  # several examples per sign: a sign is as like the piece as its best example
        from ilm.eye import by_sign

        S = by_sign(seen, known, n_vocab, labels=labels, match=eye.match)
    top = np.argsort(-S, axis=1)[:, :k]
    sim = np.take_along_axis(S, top, 1)
    ink = cells.reshape(len(cells), -1).sum(1) / 255.0 / ink_mean
    by_start = {}
    for s, (i, j) in enumerate(segs):
        by_start.setdefault(i, []).append(s)
    logp = lambda ctxs, ys: np.log((1 - eps) * mem.prob(np.asarray(ctxs, np.int64), np.asarray(ys, np.int64)) + eps / n_vocab)
    h3 = lambda signs: ([1, 1, 1] + [v + 2 for v in signs])[-3:]
    # beam over atoms: a state is (score, signs so far, pieces so far, the column at which the last piece read ended,
    # the log-probability by letters of the word being read, the three words before it)
    def closed(batch, cost):
        """For states whose word is closed by a gap that costs `cost` by letters: what the word layer adds, and the words then before."""
        if words is None:
            return [(0.0, st[5]) for st in batch]
        out, idx, rows = [(0.0, st[5]) for st in batch], [], []
        for r, st in enumerate(batch):
            signs = st[1]
            n = 0
            while n < len(signs) and signs[-1 - n] != space:
                n += 1
            if n == 0:
                continue
            w = words["index"].get("".join(words["vocab"][v] for v in signs[len(signs) - n :]), -1)
            out[r] = (None, (st[5] + (w + 2 if w >= 0 else 0,))[-3:])
            idx.append(w)
            rows.append(r)
        if rows:
            ctx = np.asarray([batch[r][5] for r in rows], np.int64)
            y = np.asarray(idx, np.int64)
            pw = np.zeros(len(rows))
            seen = y >= 0
            if seen.any():
                pw[seen] = words["mem"].prob(ctx[seen], y[seen] + 2)
            a = words["share"]
            for r, p in zip(rows, pw):
                by_letters = batch[r][4] + float(cost[r])  # log P_l of the word and its gap
                out[r] = (float(np.log((1 - a) * p * np.exp(-by_letters) + a)), out[r][1])
        return out

    beams = {0: [(0.0, (), (), None, 0.0, (0, 0, 0))]}
    for i in range(len(A)):
        if i not in beams:
            continue
        states = sorted(beams.pop(i), key=lambda z: -z[0])[:beam]
        if dirt and atom_ink[i] < dirt:  # this run of ink may be dirt: passed over at the cost of its ink
            beams.setdefault(i + 1, []).extend((st[0] - weight * atom_ink[i],) + st[1:] for st in states)
        gaps_here = [model(A[i][0] - st[3]) if st[3] is not None else (0.0, -np.inf) for st in states]
        starts = [(st[0] + inside, st[1], st[2], st[4], st[5]) for st, (inside, between) in zip(states, gaps_here) if inside >= between - margin]  # not clearly a space: the letters may belong to one word
        spaced = [(st, between) for st, (inside, between) in zip(states, gaps_here) if between >= inside - margin]  # not clearly inside a word: a space may stand here, at its cost under the memory
        if spaced:
            cost = logp([h3(st[1]) for st, _ in spaced], [space + 2] * len(spaced))
            more = closed([st for st, _ in spaced], cost)
            starts += [(st[0] + between + float(c) + add, st[1] + (space,), st[2], 0.0, before) for (st, between), c, (add, before) in zip(spaced, cost, more)]
        here = by_start.get(i, [])
        if not here or not starts:
            continue
        cand = np.concatenate([top[s] for s in here])  # every sign offered by a piece that starts here
        ctx = np.asarray([h3(st[1]) for st in starts], np.int64)
        lp = logp(np.repeat(ctx, len(cand), 0), np.tile(cand + 2, len(starts))).reshape(len(starts), len(cand))  # one call to the memory for this atom
        for a, s in enumerate(here):
            j = segs[s][1]
            shape = weight * sim[s] * ink[s]
            end = A[j - 1][1]
            for b, (score, signs, pieces, by_letters, before) in enumerate(starts):
                for m in range(k):
                    step = float(lp[b, a * k + m])
                    beams.setdefault(j, []).append((score + float(shape[m]) + step, signs + (int(top[s, m]),), pieces + (s,), end, by_letters + step, before))
    last = beams.get(len(A), [(0.0, (), (), None, 0.0, (0, 0, 0))])
    if words is None:
        final = max(last, key=lambda z: z[0])
    else:  # the line's end closes its last word
        cost = logp([h3(st[1]) for st in last], [space + 2] * len(last))
        more = closed(last, cost)
        final = last[int(np.argmax([st[0] + float(c) + add for st, c, (add, _) in zip(last, cost, more)]))]
    pieces = [cells[s] for s in final[2]]
    return list(final[1]), pieces


def same_form(eye, cells, alike):
    """Which pieces are the same form. On a real page a letter never has quite the
    same pixels twice, so pieces are grouped by the eye: taken in order, a piece joins
    the first form whose first piece it matches at `alike` or more, or starts a new
    form. Returns (rep, form): the index of each form's first piece, and the form of
    every piece."""
    import torch

    seen = eye.look(cells)
    rep, form = [], np.zeros(len(cells), np.int64)
    for a in range(len(cells)):
        if rep:
            m = eye.match(seen[a : a + 1], seen[torch.as_tensor(rep)])[0]
            j = int(torch.argmax((m >= alike).float())) if bool((m >= alike).any()) else -1
        else:
            j = -1
        if j < 0:
            rep.append(a)
            j = len(rep) - 1
        form[a] = j
    return np.asarray(rep, np.int64), form


def line_slant(images, narrow=22):
    """The slant of a page of lines from the ink of its atoms (as `ilm.eye.slant`).
    Only atoms no wider than `narrow` columns are used: wider ones are letters joined
    together, whose ink says little about how a letter leans."""
    from ilm.eye import slant, slant_moments

    cells = [centred(im[:, a:b]) for im in images for a, b in atoms(im, wide=10 ** 9) if b - a <= narrow]
    return slant(slant_moments(np.stack(cells))) if cells else 0.0


def letter_height(images):
    """The height of a typical letter on a page of lines: the median height of the ink of its atoms."""
    hs = []
    for im in images:
        for a, b in atoms(im, wide=10 ** 9):
            rows = np.flatnonzero(im[:, a:b].max(1) > 24)
            if len(rows):
                hs.append(rows[-1] - rows[0] + 1)
    return float(np.median(hs)) if hs else 0.0


def to_size(line, scale):
    """The line made `scale` times as large about its baseline (row UP), in a line of the usual height."""
    if abs(scale - 1) < 0.03:
        return line
    h, w = line.shape
    big = np.asarray(Image.fromarray(line).resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS))
    base = int(round(UP * scale))
    out = np.zeros((CELL, big.shape[1]), np.uint8)
    top = base - UP  # the row of the resized line that lands on row 0
    r0, r1 = max(top, 0), min(top + CELL, big.shape[0])
    out[r0 - top : r1 - top] = big[r0:r1]
    return out


def read_lines(images, eye, known, mem, eps, n_vocab, space, weight, ink_mean, printed, rounds=3, alike=0.97, reference=None, passes=2, own_height=None, sense_for_gaps=False, always=False, depth=0.45, max_atoms=4, letter=None, dirt=0.0, words=None):
    """Read a page given as line images, with no cell given. Each line is read by
    `read_line`; then the page decides what each of its pieces is (`ilm.settle`):
    pieces that look alike are one form (`same_form`). With passes=2 the reader then
    takes the page's own forms as examples of their signs (their mean description, as
    the eye stores examples of a hand) and reads the lines again, so that letters it
    could not cut apart at first sight are cut with the face's own letters in mind;
    and the page decides once more. own_height: `letter_height` of lines in the reader's
    own print; if given, the page is first resized so that its typical letter has that
    height. reference: `line_slant` of lines in the reader's own print; if given, the
    page's slant is measured and the lines are stood upright before they are cut.
    Returns (first, after): the signs of every line at first reading and at the end."""
    import torch

    from ilm import settle

    if own_height:  # E54: the page is first brought to the reader's own size, so that every measure below is in the reader's units
        h = letter_height(images)
        if h > 0:
            images = [to_size(im, own_height / h) for im in images]
    if reference is not None:
        t = line_slant(images) - reference
        if abs(t) >= 0.05:  # below this the measure cannot tell a slant from none (E48: upright faces measure up to 0.03)
            images = [upright(im, t) for im in images]
    gaps = [g for im in images for g in gaps_of(im, ink_mean, dirt)]
    gap = gap_model(gaps) if sense_for_gaps == True else (space_gap_mixture(gaps, cap=97 if dirt else None) if sense_for_gaps == "mixture" else space_gap(gaps))
    protos, labels, first, after = known, None, None, None
    for _ in range(passes):
        read, cells, where = [], [], []
        for li, im in enumerate(images):
            signs, pieces = read_line(im, eye, protos, mem, eps, n_vocab, space, weight, ink_mean, gap, labels=labels, always=always, depth=depth, max_atoms=max_atoms, dirt=dirt, words=words)
            read.append(signs)
            k = 0
            for pos, s in enumerate(signs):
                if s != space:
                    cells.append(pieces[k])
                    where.append((li, pos))
                    k += 1
        if first is None:
            first = read
        if not cells:
            return first, read
        cells = np.stack(cells)
        rep, form = same_form(eye, cells, alike)
        hist, inst, at = [space], [-1], {}
        for li, signs in enumerate(read):  # the page as one stream, lines joined by a space
            for pos, s in enumerate(signs):
                at[(li, pos)] = len(hist)
                hist.append(s)
                inst.append(-1)
            hist.append(space)
            inst.append(-1)
        hist, inst = np.asarray(hist, np.int64), np.asarray(inst, np.int64)
        for i, key in enumerate(where):
            inst[at[key]] = form[i]
        seen = eye.look(cells)
        full = (weight * eye.match(seen[torch.as_tensor(rep)], known).numpy()).astype(np.float32)
        full[:, ~printed] = -1e4
        right = lambda h, tt, C: settle.right_log_probs(mem, eps, n_vocab, h, tt, C)
        out, _ = settle.settle(hist, inst, settle.kn_left(mem, eps, n_vocab, inst), n_vocab, full, right, settle.joint_score(mem, eps, n_vocab, inst, full), rounds=rounds,
                               injective=False)  # a letter may fall into more than one group, so two forms may share a sign
        after = [[int(out[at[(li, pos)]]) for pos in range(len(signs))] for li, signs in enumerate(read)]
        # the page's own forms become examples of their signs
        sign_of = np.array([int(out[at[key]]) for key in where])
        extra, lab = [], []
        for c in np.unique(sign_of):
            m = seen[torch.as_tensor(np.flatnonzero(sign_of == c))]
            shape = torch.nn.functional.normalize(m[:, :-6].mean(0), dim=0)
            extra.append(torch.cat([shape, m[:, -6:].mean(0)]))
            lab.append(int(c))
        protos = torch.cat([known, torch.stack(extra)])
        labels = np.concatenate([np.arange(n_vocab), np.asarray(lab, np.int64)])
    return first, after


def line_frame(profile, by="band"):
    """Where a line of print sits, from its ink per row: (top of the small letters,
    baseline). by="band": the rows of the small letters hold most of a line's ink, so
    the band is the longest run of rows with at least half the ink of a well-inked row
    (the 90th percentile). by="edges": the baseline is the row after which the ink
    falls most, the top the row at which it rises most. Neither is right for every
    face; `page_to_lines` lets the eye choose."""
    p = np.asarray(profile, np.float64)
    if len(p) < 4 or p.max() <= 0:
        return 0, len(p) - 1
    if by == "edges":
        fall = p[:-1] - p[1:]
        base = int(np.argmax(fall[len(p) // 3 :]) + len(p) // 3)
        rise = p[1:] - p[:-1]
        top = int(np.argmax(rise[: max(base - 1, 1)]) + 1) if base > 1 else 0
        return top, base
    dense = p >= 0.5 * np.percentile(p, 90)
    edges = np.flatnonzero(np.diff(np.r_[0, dense.astype(np.int8), 0]))
    top, end = max(zip(edges[::2], edges[1::2]), key=lambda r: r[1] - r[0])
    return int(top), int(end) - 1


def lines_of_page(ink, threshold=24, share=None):
    """The lines of a page of ink (uint8, ink high): (first row, last row + 1) of each
    run of inked rows. On a clean page (share=None, as in E55) a row is inked if it
    holds any ink. On a photographed page (E56) a row is inked if it holds more than
    `share` of the ink of a well-inked row (the 95th percentile); runs closer together
    than a quarter of a typical run are one line (a descender's rows hold little ink),
    and runs shorter than two fifths of a typical run are specks."""
    if share is None:
        on = (ink > threshold).sum(1) > 0
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
        return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    rows = (ink > threshold).sum(1).astype(np.float64)
    rows = np.convolve(rows, np.ones(3) / 3, mode="same")
    on = rows > share * max(np.percentile(rows, 95), 1.0)
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    runs = [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]
    if not runs:
        return []
    typical = float(np.median([b - a for a, b in runs]))
    merged = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] < 0.25 * typical:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    typical = float(np.median([b - a for a, b in merged]))
    return [(a, b) for a, b in merged if b - a >= 0.4 * typical]


def page_to_lines(ink, own_height, eye=None, known=None, likeness=False, share=None):
    """A page image of any size as lines in the reader's frame. The lines are runs of
    inked rows; the height of the small letters is the median over the lines of
    baseline minus top (`line_frame`); the page is resized so that this height is the
    reader's own (`own_height`: the same measure on lines of the reader's print), and
    each line is cut out with its baseline at row UP. With an eye and the reader's
    prototypes, both ways of finding the frame are tried and the one under which the
    page's runs of ink look most like print the reader knows is kept. Returns the line images."""
    runs = [r for r in lines_of_page(ink, share=share) if r[1] - r[0] >= 4]
    if not runs:
        return (-1.0, []) if likeness else []
    whole = runs
    if share is not None:  # E56: rows with little ink were left out of the runs, and with them the tails of p, g, y and the comma; a line's strip reaches halfway to its neighbours
        between = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        half = int(np.median(between)) // 2 if between else (runs[0][1] - runs[0][0]) // 2
        mids = [(runs[i][1] + runs[i + 1][0]) // 2 for i in range(len(runs) - 1)]
        whole = [(max(runs[i][0] - half, 0) if i == 0 else mids[i - 1], min(runs[i][1] + half, ink.shape[0]) if i == len(runs) - 1 else mids[i]) for i in range(len(runs))]

    def cut(by):
        frames = [line_frame((ink[a:b] > 24).sum(1), by) for a, b in runs]
        height = float(np.median([base - top + 1 for top, base in frames]))
        scale = own_height / max(height, 1.0)
        out = []
        for (a, b), (a2, b2), (top, base) in zip(runs, whole, frames):
            strip = ink[a2:b2]
            base = base + (a - a2)
            cols = np.flatnonzero(strip.max(0) > 24)
            strip = strip[:, max(cols[0] - 2, 0) : cols[-1] + 3]
            h, w = strip.shape
            big = np.asarray(Image.fromarray(strip).resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)) if abs(scale - 1) > 0.02 else strip
            row = int(round((base + 1) * scale)) - 1  # the baseline row in the resized strip: the last row of the small letters
            line = np.zeros((CELL, big.shape[1]), np.uint8)
            top_row = row - (UP - 1)  # the strip row that lands on row 0, so that the baseline row lands on row UP - 1
            r0, r1 = max(top_row, 0), min(top_row + CELL, big.shape[0])
            if r1 > r0:
                line[r0 - top_row : r1 - top_row] = big[r0:r1]
            out.append(line)
        return out

    if eye is None:
        return cut("band")
    best = None
    for by in ("band", "edges"):
        got = cut(by)
        cells = [centred(im[:, a:b]) for im in got[:8] for a, b in atoms(im, wide=10 ** 9) if b - a <= 22]
        like = float(eye.match(eye.look(np.stack(cells)), known).max(1).values.mean()) if cells else -1.0
        if best is None or like > best[0]:
            best = (like, got)
    return best if likeness else best[1]


def own_letter_height(font, text):
    """`line_frame`'s height of the small letters on a line of the reader's own print."""
    top, base = line_frame((render_line(text, font) > 24).sum(1))
    return base - top + 1


def page_grain(gray):
    """The grain of a grey page: the spread of the difference between neighbouring
    pixels, from its median (most neighbours lie both on the ground, so print does not
    count), as the standard deviation of one pixel."""
    g = np.asarray(gray, np.float32)
    return float(np.median(np.abs(g[:, 1:] - g[:, :-1])) / 0.6745 / np.sqrt(2.0))


def clean_page(gray, spread=None, floor=None, quiet=None, ramp=None):
    """Ink from a grey page as a camera gives it (dark print on a lighter ground that
    may be unevenly lit): the ground is the page itself with the print spread away (a
    running maximum, then a blur, over about four lines), and ink is how much darker
    than its ground a pixel is, as a share of the ground. quiet: if given, the page is
    first smoothed until its grain (`page_grain`) is that share of the darkness of its
    print; grain is alike nowhere and print is alike over the width of a stroke, so
    smoothing takes more from the grain than from the print. Returns uint8, ink high."""
    from PIL import ImageFilter

    g = np.asarray(gray, np.float32)
    k = spread or max(15, (min(g.shape) // 12) | 1)
    k = k | 1

    def ink_of(g):
        im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))
        ground = np.asarray(im.filter(ImageFilter.MaxFilter(min(k, 31))).filter(ImageFilter.GaussianBlur(k)), np.float32)
        ink = np.clip((ground - g) / np.maximum(ground, 1.0), 0, 1)
        return ink, ground

    ink, ground = ink_of(g)
    top = np.percentile(ink, 99.5)
    if quiet:
        grain = page_grain(g) / max(float(np.median(ground)) * max(top, 1e-3), 1.0)  # in units of the darkness of the print
        if grain > quiet:  # a Gaussian of width s leaves 1 / (2 s sqrt(pi)) of white grain
            s = grain / (2.0 * np.sqrt(np.pi) * quiet)
            g = np.asarray(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(float(s))), np.float32)
            ink, ground = ink_of(g)
            top = np.percentile(ink, 99.5)
    ink = np.clip(ink / max(top, 1e-3), 0, 1)
    if floor is None:  # the level that best parts ground from print on this page (Otsu), so that blur does not fatten the strokes nor noise speckle the ground
        hist, edges = np.histogram(ink, bins=64, range=(0, 1))
        w = np.cumsum(hist) / hist.sum()
        m = np.cumsum(hist * (edges[:-1] + edges[1:]) / 2) / hist.sum()
        between = (m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-9)
        floor = float(edges[int(np.argmax(between[:-1])) + 1])
    return (np.clip((ink - floor) / max(ramp or (1 - floor), 1e-3), 0, 1) * 255).astype(np.uint8)  # what is only a little darker than its ground is ground; with a ramp, what is darker than the floor by the ramp is full ink


def page_tilt(ink, limit=5.0, step=0.25):
    """The tilt of a page in degrees: the turn under which its rows of print are most
    distinct (the squared change of ink from row to row, summed, is greatest). One
    number for the page, found from its own ink; searched within `limit` degrees."""
    small = Image.fromarray(ink)
    if max(ink.shape) > 900:
        f = 900 / max(ink.shape)
        small = small.resize((int(ink.shape[1] * f), int(ink.shape[0] * f)), Image.BILINEAR)

    def sharp(angle):
        p = np.asarray(small.rotate(angle, resample=Image.BILINEAR), np.float64).sum(1)
        return float(((p[1:] - p[:-1]) ** 2).sum())

    angles = np.arange(-limit, limit + 1e-9, step)
    best = float(angles[int(np.argmax([sharp(a) for a in angles]))])
    fine = np.arange(best - step, best + step + 1e-9, step / 5)
    return float(fine[int(np.argmax([sharp(a) for a in fine]))])


def level(ink, tilt):
    """The page turned back by its tilt."""
    return ink if abs(tilt) < 0.05 else np.asarray(Image.fromarray(ink).rotate(tilt, resample=Image.BICUBIC))


def photograph_to_lines(gray, own_height, eye, known, sense, floors=(0.2, 0.3, 0.4, 0.5), quiet=0.04, ramp=0.3, details=False):
    """A grey photograph of a page as lines in the reader's frame (E56). Everything is
    measured from the page itself: its ground (the lighting), its grain (the page is
    smoothed until the grain is the share `quiet` of the darkness of the print), and
    its tilt (`page_tilt`, measured once). Ink runs from nothing at a floor to full
    over `ramp`, so that strokes come out solid as in the reader's own print. The
    floor is the one choice left, and it is judged by sense: `sense(images)` is the
    mean log-probability per sign of a first reading of the page's first lines, and
    the floor under which the page reads most sensibly is kept. A sharp page keeps
    its fine strokes at a low floor; a blurred or grainy one needs a higher one.
    With details=True returns (lines, what was measured: grain, tilt, the floor kept
    and the sense and number of lines at every floor)."""
    tilt = page_tilt(clean_page(gray, quiet=quiet))
    best, tried = None, {}
    for floor in floors:
        got = page_to_lines(level(clean_page(gray, floor=floor, quiet=quiet, ramp=ramp), tilt), own_height, eye, known, share=0.04)
        score = float(sense(got)) if got else float("-inf")
        tried[str(floor)] = dict(lines=len(got), sense=score if np.isfinite(score) else None)
        if got and (best is None or score > best[0]):
            best = (score, got, floor)
    lines_found = best[1] if best else []
    if details:
        return lines_found, dict(grain=page_grain(gray), tilt=tilt, floor=best[2] if best else None, floors=tried)
    return lines_found


def sense_of_first_lines(eye, known, mem, eps, n_vocab, space, weight, ink_mean, count=6, dirt=0.0, parts=False):
    """sense(images) for `photograph_to_lines`: the first `count` lines are read once
    (`read_line`, with the page's own word gaps) and the mean log-probability per sign
    under the count memory of order four is returned."""

    def sense(images):
        images = images[:count]
        gaps = [g for im in images for g in gaps_of(im, ink_mean, dirt)]
        gap = space_gap_mixture(gaps, cap=97 if dirt else None) if gaps else np.inf
        total, signs_read, like, ink = 0.0, 0, 0.0, 0.0
        for im in images:
            signs, pieces = read_line(im, eye, known, mem, eps, n_vocab, space, weight, ink_mean, gap, always=True, depth=0.8, max_atoms=6, dirt=dirt)
            if not signs:
                continue
            S = np.asarray([1, 1, 1] + [v + 2 for v in signs], np.int64)
            ctx = np.stack([S[:-3], S[1:-2], S[2:-1]], 1)
            total += float(np.log((1 - eps) * mem.prob(ctx, S[3:]) + eps / n_vocab).sum())
            signs_read += len(signs)
            if pieces:
                cells = np.stack(pieces)
                sim = eye.match(eye.look(cells), known).numpy()[np.arange(len(cells)), [v for v in signs if v != space]]
                w = cells.reshape(len(cells), -1).sum(1) / 255.0
                like += float((sim * w).sum())
                ink += float(w.sum())
        if not signs_read:
            return -np.inf
        return (total / signs_read, like / max(ink, 1e-9)) if parts else total / signs_read

    return sense
