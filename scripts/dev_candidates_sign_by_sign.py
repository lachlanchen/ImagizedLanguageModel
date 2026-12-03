"""Development, not a registered test: a few candidates scored sign by sign with a field, beside the learner.

The learner joins its views at every yes-or-no question of a sign's path, and a join at a fork cannot see whether
two views' mass inside a branch falls on the same signs (IlmTheory/Overlap.lean; scripts/dev_overlap_within_a_branch.py
measured 0.14 bits per token lost that way with two counted views). The way back that the theorem names is a product
formed sign by sign over a few candidates. This script builds that part alone, as cheaply as it can be built, and
asks what it adds to the learner as it stands.

The part, one pass, every sign scored before it is learned from:

  candidates   the signs kept as followers of the last three, the last two and the last sign (up to 4, 8 and 16;
               when a list is full the least counted follower gives way), and one more candidate, "another sign";
  score        for a candidate y: a bias, a weight for each list times log((count of y + 1/2) / (count of the list +
               (followers + 1)/2)), and, with the field, the inner product of the field with a vector of y at each of
               four rates of fading. The field is the fading sum of a vector for each sign read in the passage
               (IlmTheory/Field.lean); it is cleared where a passage ends;
  learning     one gradient step of the loss of the softmax over the candidates: the candidates' vectors, the
               weights, and the vectors of the last sixteen signs read (the field moves with them).

Beside the learner: the frozen bits of E78's arm tok_svec_reset give the learner's probability p of the sign that
came. The mixture

    (1 - s) p(y)  +  s ( c(y) [y is a candidate]  +  c(another sign) p(y) )

is a distribution over the signs for any share s fixed before the sign is seen; s is learned by one gradient step a
sign, one share for each state of the lists and each eighth of the largest candidate probability. A linear mixture
is the weakest join there is (in the measurement of two counted views it gave a third of what the product gave), so
what it gains here is a lower bound on what the part would give inside the learner's join.

Arms: field (the part as described), counts (no field: what the follower lists alone add to a learner that already
counts those contexts; the control).

    python3 -W ignore scripts/dev_candidates_sign_by_sign.py field 24
    python3 -W ignore scripts/dev_candidates_sign_by_sign.py counts 24

Each result is added to references/evidence/candidates_sign_by_sign/development.json; per-sign bits of the mixture
go to data/dev/candidates/<arm>_<log2 tokens>.npy.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/candidates_sign_by_sign/development.json"
WORK = ROOT / "data/dev/candidates"
SCALES = np.array([0.5, 0.9, 0.98, 0.995])  # the learner's four rates of fading (E72)
DIM = 64


@njit(cache=True)
def put(tok, cnt, row, y):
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
def run(T, B, n, end, D, scales, use_field, eta_v, eta_u, eta_s, bits2, bits3, learn_back, seed, node, bit, length, ext, M1, M2, M3, P, pair_bits, svec, two):
    """One pass. With `ext` of one row for each sign, also writes what the part says at every question on the path of the
    sign that came: the candidates' mass on the yes side and on the no side of that question (columns 2d and 2d + 1)."""
    N = len(T)
    masses = ext.shape[0] == N
    S = len(scales)
    KMAX = M1 + M2 + M3 + P
    past = np.zeros(max(P, 1), np.int64)  # the last P signs of the passage, newest first
    np_ = 0
    ar = np.full(8, 0.5)
    ar_acc = np.full(8, 1e-8)
    rc = np.zeros(KMAX)
    t1 = np.full((n, M1), -1, np.int32)
    c1 = np.zeros((n, M1), np.int32)
    n2, n3 = 1 << bits2, 1 << bits3
    t2 = np.full((n2, M2), -1, np.int32)
    c2 = np.zeros((n2, M2), np.int32)
    g2 = np.zeros(n2, np.uint32)
    t3 = np.full((n3, M3), -1, np.int32)
    c3 = np.zeros((n3, M3), np.int32)
    g3 = np.zeros(n3, np.uint32)
    np.random.seed(seed)
    U = np.random.standard_normal((n, D)) * (0.3 / np.sqrt(D))
    SU = S if svec else 1
    US = np.zeros((SU, n, D))  # with svec: what a sign adds to the field at each rate, beyond its one vector
    NP2 = (1 << pair_bits) if pair_bits > 0 else 1
    U2 = np.zeros((NP2, D))  # with pair_bits: a vector for a pair of neighbouring signs, added to the field with the second
    ring2 = np.full(learn_back, -1, np.int64)
    V = np.zeros((S, n + 1, D))  # row n: "another sign"
    bias = np.zeros(n)
    a = np.full((8, 3), 0.5)
    a_acc = np.full((8, 3), 1e-8)
    ao = np.full((8, 3), 0.5)
    ao_acc = np.full((8, 3), 1e-8)
    bo = np.zeros(8)
    bo_acc = np.full(8, 1e-8)
    theta = np.full((8, 8), -1.4)  # the share of the part, by state of the lists and by eighth of the largest candidate probability
    theta_acc = np.full((8, 8), 1e-8)
    F = np.zeros((S, D))
    dF = np.zeros((S, D))
    ring = np.zeros(learn_back, np.int64)
    held = 0  # signs of the passage in the ring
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
    mix = np.zeros(N, np.float32)
    own = np.zeros(N, np.float32)
    among = np.zeros(N, np.uint8)
    size = np.zeros(N, np.uint8)
    half = 0.5
    for t in range(N):
        y = T[t]
        if t < 3:
            mix[t] = B[t]
            continue
        x1, x2, x3 = T[t - 1], T[t - 2], T[t - 3]
        h2 = (np.uint64(x1) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(x2) * np.uint64(0xC2B2AE3D27D4EB4F)) >> np.uint64(20)
        r2 = np.int64(h2 & np.uint64(n2 - 1))
        k2 = np.uint32((h2 >> np.uint64(bits2)) & np.uint64(0xFFFFFFFF)) | np.uint32(1)
        h3 = (h2 * np.uint64(0x165667B19E3779F9) + np.uint64(x3) * np.uint64(0x27D4EB2F165667C5)) >> np.uint64(17)
        r3 = np.int64(h3 & np.uint64(n3 - 1))
        k3 = np.uint32((h3 >> np.uint64(bits3)) & np.uint64(0xFFFFFFFF)) | np.uint32(1)
        if two:  # a context has two places; it is looked for in both
            if g2[r2] != k2 and g2[r2 ^ 1] == k2:
                r2 ^= 1
            if g3[r3] != k3 and g3[r3 ^ 1] == k3:
                r3 ^= 1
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
        for k in range(K):
            rc[k] = 0.0
        for i in range(np_):  # the signs the passage has just shown are candidates too
            z = past[i]
            if stamp[z] != t:
                stamp[z] = t
                where[z] = K
                cand[K] = z
                feat[K, 0] = 0.0
                feat[K, 1] = 0.0
                feat[K, 2] = 0.0
                rc[K] = 0.0
                K += 1
            rc[where[z]] += 1.0
        for k in range(K):
            rc[k] = np.log(1.0 + rc[k])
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
            v = bias[z] + a[st, 0] * feat[k, 0] + a[st, 1] * feat[k, 1] + a[st, 2] * feat[k, 2] + ar[st] * rc[k]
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
        big = 0.0
        for k in range(K + 1):
            pr[k] /= z_
            if k < K and pr[k] > big:
                big = pr[k]
        hit = where[y] if stamp[y] == t else -1
        if masses:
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
                ext[t, 2 * d] = m1
                ext[t, 2 * d + 1] = m0
        # beside the learner
        pL = 2.0 ** (-np.float64(B[t]))
        pc = pr[hit] if hit >= 0 else 0.0
        part = pc + pr[K] * pL
        bn = min(7, int(8 * big))
        lam = 1.0 / (1.0 + np.exp(-theta[st, bn]))
        pm = (1.0 - lam) * pL + lam * part
        mix[t] = -np.log2(pm)
        own[t] = -np.log2(max(pr[hit] if hit >= 0 else pr[K], 1e-30))
        among[t] = 1 if hit >= 0 else 0
        size[t] = K
        gth = -(part - pL) * lam * (1.0 - lam) / pm
        theta_acc[st, bn] += gth * gth
        theta[st, bn] -= eta_s * gth / np.sqrt(theta_acc[st, bn])
        # one step of the part's own loss
        tgt = hit if hit >= 0 else K
        if use_field:
            for s in range(S):
                for d in range(D):
                    dF[s, d] = 0.0
        ga = np.zeros(3)
        gr = 0.0
        for k in range(K + 1):
            g = pr[k] - (1.0 if k == tgt else 0.0)
            z = cand[k] if k < K else n
            if k < K:
                bias[z] -= eta_v * g
                ga[0] += g * feat[k, 0]
                ga[1] += g * feat[k, 1]
                ga[2] += g * feat[k, 2]
                gr += g * rc[k]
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
        if P > 0:
            ar_acc[st] += gr * gr
            ar[st] -= eta_s * gr / np.sqrt(ar_acc[st])
        go = pr[K] - (1.0 if tgt == K else 0.0)
        bo_acc[st] += go * go
        bo[st] -= eta_s * go / np.sqrt(bo_acc[st])
        if use_field and eta_u > 0:
            for i in range(held):
                x = ring[i]  # the sign read i + 1 places back
                x2_ = ring2[i]
                for d in range(D):
                    step = 0.0
                    for s in range(S):
                        step += pw[i, s] * dF[s, d]
                    step *= eta_u
                    U[x, d] -= step
                    for s in range(S):
                        F[s, d] -= pw[i, s] * step
                    if x2_ >= 0:
                        U2[x2_, d] -= step
                        for s in range(S):
                            F[s, d] -= pw[i, s] * step
                    if svec:
                        for s in range(S):
                            st_ = eta_u * pw[i, s] * dF[s, d]
                            US[s, x, d] -= st_
                            F[s, d] -= pw[i, s] * st_
        # the followers
        if g3[r3] != k3:
            if two:  # of the two places the one that has counted less gives way
                sa, sb = 0, 0
                for m in range(M3):
                    sa += c3[r3, m]
                    sb += c3[r3 ^ 1, m]
                if sb < sa:
                    r3 ^= 1
            g3[r3] = k3
            for m in range(M3):
                t3[r3, m] = -1
                c3[r3, m] = 0
        put(t3, c3, r3, y)
        if g2[r2] != k2:
            if two:
                sa, sb = 0, 0
                for m in range(M2):
                    sa += c2[r2, m]
                    sb += c2[r2 ^ 1, m]
                if sb < sa:
                    r2 ^= 1
            g2[r2] = k2
            for m in range(M2):
                t2[r2, m] = -1
                c2[r2, m] = 0
        put(t2, c2, r2, y)
        put(t1, c1, x1, y)
        # the field
        if y == end:
            np_ = 0
        elif P > 0:
            for i in range(min(np_, P - 1), 0, -1):
                past[i] = past[i - 1]
            past[0] = y
            if np_ < P:
                np_ += 1
        if y == end:
            held = 0
            for s in range(S):
                for d in range(D):
                    F[s, d] = 0.0
        elif use_field:
            pi_ = -1
            if pair_bits > 0 and held > 0:
                pi_ = np.int64(((np.uint64(x1) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(y) * np.uint64(0xC2B2AE3D27D4EB4F)) >> np.uint64(24)) & np.uint64(NP2 - 1))
            for s in range(S):
                for d in range(D):
                    add = U[y, d]
                    if pi_ >= 0:
                        add += U2[pi_, d]
                    if svec:
                        add += US[s, y, d]
                    F[s, d] = scales[s] * F[s, d] + pw[0, s] * add
            for i in range(min(held, learn_back - 1), 0, -1):
                ring[i] = ring[i - 1]
                ring2[i] = ring2[i - 1]
            ring[0] = y
            ring2[0] = pi_
            if held < learn_back:
                held += 1
    return mix, own, among, size, theta, a


def main(arm, lg, eta_v=0.05, eta_u=0.02, tag="", m1=16, m2=8, m3=4, past=0, dim=DIM, pairs=0, svec=0, bits=22, two=0, base=""):
    assert arm in ("field", "counts")
    t0 = time.process_time()
    info = json.loads((ROOT / "data/e65/tokens.json").read_text())
    n, end = info["signs"], info["line_end_token"]
    N = 1 << lg
    T = np.asarray(np.memmap(ROOT / "data/e65/tokens.raw", dtype=np.int64, mode="r")[:N], np.int64)
    B = np.asarray(np.load(ROOT / (f"data/e69/{base}.npy" if base else "data/e78/tok_svec_reset.npy"), mmap_mode="r")[:N], np.float32)  # base=tok_plain: beside the learner with no field
    mix, own, among, size, theta, a = run(T, B, n, end, int(dim), SCALES, arm == "field", eta_v, eta_u, 0.05, int(bits), int(bits), 16, 0,
                                          np.zeros((1, 1), np.int32), np.zeros((1, 1), np.int8), np.zeros(1, np.int32), np.zeros((1, 1), np.float32), int(m1), int(m2), int(m3), int(past), int(pairs), bool(svec), bool(two))
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / f"{arm}{tag}_{lg}.npy", mix)
    h = N // 2
    d = (mix.astype(np.float64) - B)[h:]
    blocks = d.reshape(-1, 1 << 14).mean(1)
    inside = among[h:] == 1
    row = dict(arm=arm + tag, log2_tokens=lg, step_candidate_vectors=eta_v, step_sign_vectors=eta_u, followers_kept=[int(m3), int(m2), int(m1)], passage_signs=int(past), numbers_a_rate=int(dim), pair_vectors_log2=int(pairs), a_vector_a_rate=bool(svec), log2_contexts=int(bits), two_places_a_context=bool(two), beside=base or "tok_svec_reset",
               learner_second_half=round(float(B[h:].mean()), 4), mixture_second_half=round(float(mix[h:].mean()), 4),
               difference_second_half=round(float(d.mean()), 4), standard_error=round(float(blocks.std(ddof=1) / np.sqrt(len(blocks))), 4),
               difference_by_eighth=[round(float(x), 4) for x in (mix.astype(np.float64) - B).reshape(8, -1).mean(1)],
               sign_among_the_candidates=round(float(inside.mean()), 4), candidates_mean=round(float(size[h:].mean()), 2),
               part_bits_where_among=round(float(own[h:][inside].mean()), 4), learner_bits_where_among=round(float(B[h:][inside].mean()), 4),
               difference_where_among=round(float(d[inside].mean()), 4), difference_where_not=round(float(d[~inside].mean()), 4),
               share_by_state_and_confidence=[[round(float(1 / (1 + np.exp(-x))), 3) for x in r] for r in theta],
               cpu_seconds=round(time.process_time() - t0))
    print(json.dumps(row))
    rows = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    rows = [r for r in rows if (r["arm"], r["log2_tokens"]) != (row["arm"], lg)] + [row]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(
        what="Development: a part that scores a few candidates (followers of the last three, two and one signs) sign by sign, with and without a field of fading sums of sign vectors, "
             "mixed linearly with the frozen bits of E78's learner (tok_svec_reset). Bits per token on the second half of the first n tokens of MiniMind's token stream; "
             "difference = mixture less learner. A linear mixture is a lower bound on a join inside the learner. Not a registered test.",
        rows=sorted(rows, key=lambda r: (r["arm"], r["log2_tokens"]))), indent=1) + "\n")


if __name__ == "__main__":
    kw = {}
    for x in sys.argv[3:]:
        k, v = x.split("=")
        kw[k] = v if k in ("tag", "base") else float(v)
    main(sys.argv[1], int(sys.argv[2]), **kw)
