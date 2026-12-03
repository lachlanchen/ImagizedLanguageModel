"""The candidates' part: a short list of likely next signs, each scored at once by its counts and by the field.

The learner of ilm/mixer.py joins its views at every yes-or-no question on a sign's path through a tree. A join at a
fork knows how much of each view's mass lies on each side and cannot know whether two views' mass inside a branch falls
on the same signs (formal/ilm_theory/IlmTheory/Overlap.lean: `join_misses_what_product_sees`). The way back that the
theorem names is a product formed sign by sign over a few candidates, which is a view again (`overCandidates_sum`).
This module is that part.

One pass, every sign scored before it is learned from:

  candidates   the signs kept as followers of the last sign, of the last two and of the last three (lists of fixed
               length; when a list is full the least counted follower gives way), and one more, "another sign";
  score        for a candidate y: a bias; for each list a weight times log((count of y + 1/2) / (count of the list +
               (followers + 1)/2)); and the inner product of the field with a vector of y at each rate of fading.
               The field is the fading sum of a vector for each sign read in the passage (IlmTheory/Field.lean),
               scaled so that a sum of unlike vectors keeps its length at every rate; it is cleared where a passage ends;
  learning     one gradient step of the loss of the softmax over the candidates: the candidates' vectors and biases,
               the weights, and the vectors of the last signs read (the field moves with them).

What the part hands to the learner: for the sign that came, at every question on its path, the candidates' mass on the
yes side and on the no side of that question. Both are functions of what came before the sign and of the questions
already answered, so the learner may use them as one more view of that question (scripts/e90_candidates.py).

    part = Candidates(signs, page_end)
    out = part.read(ids, begin, end, tree)      # out["masses"][t - begin, 2 d], [..., 2 d + 1]; out["bits"]: the part alone
    part.save(folder); Candidates.load(folder)
"""

import json
from pathlib import Path

import numpy as np
from numba import njit


@njit(cache=True)
def _put(tok, cnt, row, y):
    """Count y as a follower in a list; when the list is full the least counted follower gives way."""
    M = tok.shape[1]
    low, at = 1 << 30, 0
    for m in range(M):
        if tok[row, m] == y:
            cnt[row, m] += 1
            return
        if tok[row, m] < 0:
            tok[row, m] = y
            cnt[row, m] = 1
            return
        if cnt[row, m] < low:
            low, at = cnt[row, m], m
    tok[row, at] = y
    cnt[row, at] = 1


@njit(cache=True)
def _first_vectors(n, D, seed):
    np.random.seed(seed)
    return np.random.standard_normal((n, D)) * (0.3 / np.sqrt(D))


@njit(cache=True)
def _run(T, begin, end, page_end, scales, use_field, eta_v, eta_u, eta_s, bits2, bits3, t1, c1, t2, c2, g2, t3, c3, g3, U, V, bias, a, a_acc, ao, ao_acc, bo, bo_acc, F, ring, si,
         node, bit, length, masses, own, among, size):
    n, D = U.shape
    S = len(scales)
    M1, M2, M3 = t1.shape[1], t2.shape[1], t3.shape[1]
    KMAX = M1 + M2 + M3
    n2, n3 = 1 << bits2, 1 << bits3
    learn_back = len(ring)
    with_masses = masses.shape[0] == end - begin
    held = si[0]  # signs of the passage in the ring
    dF = np.zeros((S, D))
    pw = np.zeros((learn_back, S))
    for i in range(learn_back):
        for s in range(S):
            pw[i, s] = np.sqrt(1.0 - scales[s] ** 2) * scales[s] ** i  # a sum of unlike vectors keeps its length at every rate
    where = np.full(n, -1, np.int64)
    stamp = np.full(n, -1, np.int64)
    cand = np.zeros(KMAX, np.int64)
    feat = np.zeros((KMAX, 3))
    sc = np.zeros(KMAX + 1)
    pr = np.zeros(KMAX + 1)
    half = 0.5
    for t in range(begin, end):
        y = T[t]
        if t < 3:
            continue
        x1, x2, x3 = T[t - 1], T[t - 2], T[t - 3]
        h2 = (np.uint64(x1) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(x2) * np.uint64(0xC2B2AE3D27D4EB4F)) >> np.uint64(20)
        r2 = np.int64(h2 & np.uint64(n2 - 1))
        k2 = np.uint32((h2 >> np.uint64(bits2)) & np.uint64(0xFFFFFFFF)) | np.uint32(1)
        h3 = (h2 * np.uint64(0x165667B19E3779F9) + np.uint64(x3) * np.uint64(0x27D4EB2F165667C5)) >> np.uint64(17)
        r3 = np.int64(h3 & np.uint64(n3 - 1))
        k3 = np.uint32((h3 >> np.uint64(bits3)) & np.uint64(0xFFFFFFFF)) | np.uint32(1)
        # the candidates and what each list says of them
        K = 0
        tot = np.zeros(3)
        cnts = np.zeros(3)
        has3 = g3[r3] == k3
        has2 = g2[r2] == k2
        for j in range(3):
            if j == 0:
                if not has3:
                    continue
                tk, ck, row, M = t3, c3, r3, M3
            elif j == 1:
                if not has2:
                    continue
                tk, ck, row, M = t2, c2, r2, M2
            else:
                tk, ck, row, M = t1, c1, x1, M1
            for m in range(M):
                z = tk[row, m]
                if z < 0:
                    break
                tot[j] += ck[row, m]
                cnts[j] += 1
                if stamp[z] != t:
                    stamp[z] = t
                    where[z] = K
                    cand[K] = z
                    feat[K, 0] = 0.0
                    feat[K, 1] = 0.0
                    feat[K, 2] = 0.0
                    K += 1
                feat[where[z], j] = ck[row, m]
        st = (4 if tot[0] > 0 else 0) + (2 if tot[1] > 0 else 0) + (1 if tot[2] > 0 else 0)
        esc = np.zeros(3)
        for j in range(3):
            if tot[j] > 0:
                den = tot[j] + half * (cnts[j] + 1)
                for k in range(K):
                    feat[k, j] = np.log((feat[k, j] + half) / den)
                esc[j] = np.log(half * (cnts[j] + 1) / den)
            else:
                for k in range(K):
                    feat[k, j] = 0.0
        top = -1e30
        for k in range(K):
            z = cand[k]
            v = bias[z] + a[st, 0] * feat[k, 0] + a[st, 1] * feat[k, 1] + a[st, 2] * feat[k, 2]
            if use_field:
                for s in range(S):
                    for d in range(D):
                        v += F[s, d] * V[s, z, d]
            sc[k] = v
            if v > top:
                top = v
        v = bo[st] + ao[st, 0] * esc[0] + ao[st, 1] * esc[1] + ao[st, 2] * esc[2]
        if use_field:
            for s in range(S):
                for d in range(D):
                    v += F[s, d] * V[s, n, d]
        sc[K] = v
        if v > top:
            top = v
        z_ = 0.0
        for k in range(K + 1):
            pr[k] = np.exp(sc[k] - top)
            z_ += pr[k]
        for k in range(K + 1):
            pr[k] /= z_
        hit = where[y] if stamp[y] == t else -1
        if with_masses:
            for d in range(length[y]):
                nd = node[y, d]
                m1, m0 = 0.0, 0.0
                for k in range(K):
                    z = cand[k]
                    if d < length[z] and node[z, d] == nd:
                        if bit[z, d] == 1:
                            m1 += pr[k]
                        else:
                            m0 += pr[k]
                masses[t - begin, 2 * d] = m1
                masses[t - begin, 2 * d + 1] = m0
        own[t - begin] = -np.log2(max(pr[hit] if hit >= 0 else pr[K], 1e-30))
        among[t - begin] = 1 if hit >= 0 else 0
        size[t - begin] = K
        # one step of the part's own loss
        tgt = hit if hit >= 0 else K
        if use_field:
            for s in range(S):
                for d in range(D):
                    dF[s, d] = 0.0
        ga = np.zeros(3)
        for k in range(K + 1):
            g = pr[k] - (1.0 if k == tgt else 0.0)
            z = cand[k] if k < K else n
            if k < K:
                bias[z] -= eta_v * g
                ga[0] += g * feat[k, 0]
                ga[1] += g * feat[k, 1]
                ga[2] += g * feat[k, 2]
            if use_field:
                for s in range(S):
                    for d in range(D):
                        dF[s, d] += g * V[s, z, d]
                        V[s, z, d] -= eta_v * g * F[s, d]
        for j in range(3):
            a_acc[st, j] += ga[j] * ga[j]
            a[st, j] -= eta_s * ga[j] / np.sqrt(a_acc[st, j])
            go = (pr[K] - (1.0 if tgt == K else 0.0)) * esc[j]
            ao_acc[st, j] += go * go
            ao[st, j] -= eta_s * go / np.sqrt(ao_acc[st, j])
        go = pr[K] - (1.0 if tgt == K else 0.0)
        bo_acc[st] += go * go
        bo[st] -= eta_s * go / np.sqrt(bo_acc[st])
        if use_field and eta_u > 0:
            for i in range(held):
                x = ring[i]  # the sign read i + 1 places back
                for d in range(D):
                    step = 0.0
                    for s in range(S):
                        step += pw[i, s] * dF[s, d]
                    step *= eta_u
                    U[x, d] -= step
                    for s in range(S):
                        F[s, d] -= pw[i, s] * step
        # the followers
        if g3[r3] != k3:
            g3[r3] = k3
            for m in range(M3):
                t3[r3, m] = -1
                c3[r3, m] = 0
        _put(t3, c3, r3, y)
        if g2[r2] != k2:
            g2[r2] = k2
            for m in range(M2):
                t2[r2, m] = -1
                c2[r2, m] = 0
        _put(t2, c2, r2, y)
        _put(t1, c1, x1, y)
        # the field
        if y == page_end:
            held = 0
            for s in range(S):
                for d in range(D):
                    F[s, d] = 0.0
        elif use_field:
            for s in range(S):
                for d in range(D):
                    F[s, d] = scales[s] * F[s, d] + pw[0, s] * U[y, d]
            for i in range(min(held, learn_back - 1), 0, -1):
                ring[i] = ring[i - 1]
            ring[0] = y
            if held < learn_back:
                held += 1
    si[0] = held


class Candidates:
    LISTS = ("t1", "c1", "t2", "c2", "g2", "t3", "c3", "g3")  # the followers: most of the memory, saved compressed
    REST = ("U", "V", "bias", "a", "a_acc", "ao", "ao_acc", "bo", "bo_acc", "F", "ring", "si")
    STATE = LISTS + REST

    def __init__(self, signs, page_end, keep=(64, 32, 16), dim=64, scales=(0.5, 0.9, 0.98, 0.995), bits=(22, 22), field=True, steps=(0.05, 0.02, 0.05), learn_back=16, seed=0, allocate=True):
        """keep: followers kept for the last sign, the last two, the last three. bits: log2 of the contexts of two and of
        three signs held (a context that meets another in its place takes the place). steps: of the candidates' vectors
        and biases, of the vectors of the signs read, of the weights."""
        self.config = dict(signs=int(signs), page_end=int(page_end), keep=[int(k) for k in keep], dim=int(dim), scales=[float(s) for s in scales], bits=[int(b) for b in bits], field=bool(field),
                           steps=[float(s) for s in steps], learn_back=int(learn_back), seed=int(seed))
        if not allocate:
            return
        n, D, S = int(signs), int(dim), len(scales)
        M1, M2, M3 = (int(k) for k in keep)
        self.t1, self.c1 = np.full((n, M1), -1, np.int32), np.zeros((n, M1), np.int32)
        self.t2, self.c2, self.g2 = np.full((1 << bits[0], M2), -1, np.int32), np.zeros((1 << bits[0], M2), np.int32), np.zeros(1 << bits[0], np.uint32)
        self.t3, self.c3, self.g3 = np.full((1 << bits[1], M3), -1, np.int32), np.zeros((1 << bits[1], M3), np.int32), np.zeros(1 << bits[1], np.uint32)
        self.U = _first_vectors(n, D, int(seed))
        self.V = np.zeros((S, n + 1, D))  # row n: "another sign"
        self.bias = np.zeros(n)
        self.a, self.a_acc = np.full((8, 3), 0.5), np.full((8, 3), 1e-8)  # by which lists have met their context
        self.ao, self.ao_acc = np.full((8, 3), 0.5), np.full((8, 3), 1e-8)
        self.bo, self.bo_acc = np.zeros(8), np.full(8, 1e-8)
        self.F = np.zeros((S, D))
        self.ring = np.zeros(int(learn_back), np.int64)
        self.si = np.zeros(1, np.int64)

    def read(self, ids, begin, end, tree=None):
        """Score and learn from the signs ids[begin:end]; to go on later pass the same array and the next `begin`.
        Returns bits (the part alone, with "another sign" charged as that candidate), among (the sign was a candidate),
        size (candidates), and, with a tree, masses: the candidates' mass on the yes and no side of every question on
        the path of the sign that came."""
        c = self.config
        ids = np.ascontiguousarray(ids, np.int64)
        m = end - begin
        if tree is None:
            node, bit, length, masses = np.zeros((1, 1), np.int32), np.zeros((1, 1), np.int8), np.zeros(1, np.int32), np.zeros((0, 2), np.float32)
        else:
            node, bit, length = np.ascontiguousarray(tree["node"], np.int32), np.ascontiguousarray(tree["bit"], np.int8), np.ascontiguousarray(tree["length"], np.int32)
            masses = np.zeros((m, 2 * int(length.max())), np.float32)
        own, among, size = np.zeros(m, np.float32), np.zeros(m, np.uint8), np.zeros(m, np.uint16)
        _run(ids, begin, end, c["page_end"], np.array(c["scales"]), c["field"], c["steps"][0], c["steps"][1], c["steps"][2], c["bits"][0], c["bits"][1],
             self.t1, self.c1, self.t2, self.c2, self.g2, self.t3, self.c3, self.g3, self.U, self.V, self.bias, self.a, self.a_acc, self.ao, self.ao_acc, self.bo, self.bo_acc, self.F, self.ring, self.si,
             node, bit, length, masses, own, among, size)
        return dict(bits=own, among=among, size=size, masses=masses)

    def save(self, folder, prefix="cand_"):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"{prefix}lists.npz", **{k: getattr(self, k) for k in self.LISTS})
        np.savez(folder / f"{prefix}rest.npz", **{k: getattr(self, k) for k in self.REST})
        (folder / f"{prefix}config.json").write_text(json.dumps(self.config, indent=1) + "\n")

    @classmethod
    def load(cls, folder, prefix="cand_"):
        folder = Path(folder)
        p = cls(allocate=False, **json.loads((folder / f"{prefix}config.json").read_text()))
        for name, keys in (("lists", cls.LISTS), ("rest", cls.REST)):
            z = np.load(folder / f"{prefix}{name}.npz")
            for k in keys:
                setattr(p, k, np.ascontiguousarray(z[k]))
        return p

    def gigabytes(self):
        return sum(getattr(self, k).nbytes for k in self.STATE) / 1e9
