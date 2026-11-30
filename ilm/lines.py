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


def atoms(line, threshold=24, wide=13, depth=0.45):
    """Runs of inked columns: (start, end) pairs, end exclusive. A run wider than
    `wide` columns is also cut where its ink thins out: at each lowest point of its
    column profile that is below `depth` times the profile's mean in the run (letters
    that touch are joined by little ink)."""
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
        pos = [a] + [a + x + 1 for x in cuts] + [b]
        out += [(pos[t], pos[t + 1]) for t in range(len(pos) - 1)]
    return out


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


def read_line(line, eye, known, mem, eps, n_vocab, space, weight, ink_mean, gap, max_atoms=4, max_width=40, k=8, beam=24):
    """Read one line. Returns (signs, pieces): the signs in order (spaces included) and,
    for every sign that is not a space, the cell it was read from.
    weight: shape weight per unit of similarity; ink_mean: the ink of an average printed character."""
    A = atoms(line)
    if not A:
        return [], []
    segs, cells = [], []
    for i in range(len(A)):
        for j in range(i, min(i + max_atoms, len(A))):
            if A[j][1] - A[i][0] > max_width:
                break
            if j > i and any(A[t + 1][0] - A[t][1] > gap for t in range(i, j)):
                break  # a piece does not span a space
            segs.append((i, j + 1))
            cells.append(centred(line[:, A[i][0] : A[j][1]]))
    cells = np.stack(cells)
    seen = eye.look(cells)
    S = eye.match(seen, known).numpy()
    top = np.argsort(-S, axis=1)[:, :k]
    sim = np.take_along_axis(S, top, 1)
    ink = cells.reshape(len(cells), -1).sum(1) / 255.0 / ink_mean
    by_start = {}
    for s, (i, j) in enumerate(segs):
        by_start.setdefault(i, []).append(s)
    # beam over atoms: a state is (score, signs so far, pieces so far)
    beams = {0: [(0.0, (), ())]}
    for i in range(len(A)):
        if i not in beams:
            continue
        states = sorted(beams.pop(i), key=lambda z: -z[0])[:beam]
        spaced = i > 0 and A[i][0] - A[i - 1][1] > gap
        for s in by_start.get(i, []):
            j = segs[s][1]
            ctxs, ys, meta = [], [], []
            for score, signs, pieces in states:
                hist = signs + ((space,) if spaced else ())
                h3 = ([1, 1, 1] + [v + 2 for v in hist])[-3:]
                for c, sm in zip(top[s], sim[s]):
                    ctxs.append(h3)
                    ys.append(int(c) + 2)
                    meta.append((score, hist, pieces, int(c), float(sm)))
            p = mem.prob(np.asarray(ctxs, np.int64), np.asarray(ys, np.int64))
            lp = np.log((1 - eps) * p + eps / n_vocab)
            if spaced:  # the space itself costs its probability after what was read
                sp = {}
                for score, signs, pieces in states:
                    h3 = ([1, 1, 1] + [v + 2 for v in signs])[-3:]
                    sp[signs] = float(np.log((1 - eps) * mem.prob(np.asarray([h3], np.int64), np.asarray([space + 2], np.int64))[0] + eps / n_vocab))
            for (score, hist, pieces, c, sm), l in zip(meta, lp):
                total = score + weight * sm * ink[s] + float(l) + (sp[hist[:-1]] if spaced else 0.0)
                beams.setdefault(j, []).append((total, hist + (c,), pieces + (s,)))
    final = max(beams.get(len(A), [(0.0, (), ())]), key=lambda z: z[0])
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


def read_lines(images, eye, known, mem, eps, n_vocab, space, weight, ink_mean, printed, rounds=3, alike=0.97):
    """Read a page given as line images, with no cell given: first each line by
    `read_line`, then the page decides what each of its pieces is (`ilm.settle`):
    pieces that look alike are one form (`same_form`). Returns (first, after): the signs
    of every line at first reading and after the page has decided."""
    from ilm import settle

    gaps = []
    for im in images:
        A = atoms(im)
        gaps += [A[t + 1][0] - A[t][1] for t in range(len(A) - 1)]
    gap = space_gap(gaps)
    first, cells, where = [], [], []
    for li, im in enumerate(images):
        signs, pieces = read_line(im, eye, known, mem, eps, n_vocab, space, weight, ink_mean, gap)
        first.append(signs)
        k = 0
        for pos, s in enumerate(signs):
            if s != space:
                cells.append(pieces[k])
                where.append((li, pos))
                k += 1
    if not cells:
        return first, first
    cells = np.stack(cells)
    rep, form = same_form(eye, cells, alike)
    hist, inst, at = [space], [-1], {}
    for li, signs in enumerate(first):  # the page as one stream, lines joined by a space
        for pos, s in enumerate(signs):
            at[(li, pos)] = len(hist)
            hist.append(s)
            inst.append(-1)
        hist.append(space)
        inst.append(-1)
    hist, inst = np.asarray(hist, np.int64), np.asarray(inst, np.int64)
    for t, key in enumerate(where):
        inst[at[key]] = form[t]
    full = (weight * eye.match(eye.look(cells[rep]), known).numpy()).astype(np.float32)
    full[:, ~printed] = -1e4
    right = lambda h, t, C: settle.right_log_probs(mem, eps, n_vocab, h, t, C)
    out, _ = settle.settle(hist, inst, settle.kn_left(mem, eps, n_vocab, inst), n_vocab, full, right, settle.joint_score(mem, eps, n_vocab, inst, full), rounds=rounds, injective=False)  # a letter may fall into more than one group, so two forms may share a sign
    after = [[int(out[at[(li, pos)]]) for pos in range(len(signs))] for li, signs in enumerate(first)]
    return first, after
