"""E34 (references/page_image_protocol.md): tilt the count memory by how well each
candidate character fits a 64x64 image of the page. Counting only; no gradient step.

Writes references/evidence/e34_page_image/result.json; each size is saved.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.visual_lm.ptlm_memory import BOS, RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import dense_kn  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID, CACHE = ROOT / "references/evidence/e34_page_image", ROOT / "data/e34"
A, LAMBDAS, KAPPAS, SIZES, CHUNK, SEED, NEAR, CTX = 4096, [0.5, 1.0, 2.0, 4.0], [30.0, 300.0], (19, 21, 23), 256, 20261130, 4, e14.CTX


def topic_counts(W, n_omega):
    """Anchors, and for anchors h and c: how often c was a target with h 4 to 64
    positions before it in its window (every occurrence of h counts)."""
    tc = np.bincount(W[:, 1:].reshape(-1), minlength=n_omega).astype(np.float64)
    anchors = np.argsort(-tc, kind="stable")[:A]
    aidx = -np.ones(n_omega, np.int64)
    aidx[anchors] = np.arange(A)
    Wa = aidx[W]
    N, nh = np.zeros(A * A, np.int64), np.zeros(A, np.int64)
    for d in range(NEAR, CTX + 1):
        h, c = Wa[:, : CTX + 1 - d].reshape(-1), Wa[:, d:].reshape(-1)
        ok = h >= 0
        nh += np.bincount(h[ok], minlength=A)
        ok &= c >= 0
        N += np.bincount(h[ok] * A + c[ok], minlength=A * A)
    return anchors, aidx, N.reshape(A, A), nh, tc / tc.sum()


def table(N, nh, pa, kappa):
    """T[h, c] = log((n(h,c) + kappa p(c)) / ((n(h) + kappa) p(c))); zero where c was never a target."""
    safe = np.maximum(pa, 1e-300)[None, :]
    T = np.log((N + kappa * safe) / ((nh[:, None] + kappa) * safe))
    return np.where(pa[None, :] > 0, T, 0.0).astype(np.float32)


def passes(mem, W, n_omega, aidx, anchors, tables, uni, want_tilt, want_page, log=None):
    """For every target of the windows W: the count memory's probability; for each
    (table, lambda) in want_tilt the tilted probability; for each in want_page the
    probability under the page-image distribution p(c) exp(lambda s(c)) / Z."""
    n = len(W)
    kn = np.zeros((n, CTX))
    tilt = {k: np.zeros((n, CTX)) for k in want_tilt}
    page = {k: np.zeros((n, CTX)) for k in want_page}
    names = sorted({k[0] for k in list(want_tilt) + list(want_page)})
    ua = uni[anchors]
    t0 = time.time()
    for a in range(0, n, CHUNK):
        Wc = W[a : a + CHUNK]
        m = len(Wc)
        S, Wa, rows = Wc + 2, aidx[Wc], np.arange(m)
        H = {k: np.zeros((m, A), np.float32) for k in names}
        cnt = np.zeros(m)
        for j in range(1, CTX + 1):
            if j >= NEAR:
                h = Wa[:, j - NEAR]
                ok = h >= 0
                for k in names:
                    H[k][ok] += tables[k][h[ok]]
                cnt += ok
            ctx = np.stack([S[:, j - k] if j - k >= 0 else np.full(m, BOS) for k in (3, 2, 1)], 1)
            P = dense_kn(mem, ctx, n_omega)
            y, ya = Wc[:, j], Wa[:, j]
            py = P[rows, y].astype(np.float64)
            kn[a : a + m, j - 1] = py
            Pa = P[:, anchors].astype(np.float64)
            for k in names:
                s = H[k] / np.maximum(cnt, 1)[:, None]
                sy = np.where(ya >= 0, s[rows, np.maximum(ya, 0)], 0.0).astype(np.float64)
                for lam in LAMBDAS:
                    if (k, lam) not in tilt and (k, lam) not in page:
                        continue
                    E = np.expm1(lam * s.astype(np.float64))
                    if (k, lam) in tilt:
                        tilt[(k, lam)][a : a + m, j - 1] = py * np.exp(lam * sy) / (1.0 + (Pa * E).sum(1))
                    if (k, lam) in page:
                        page[(k, lam)][a : a + m, j - 1] = uni[y] * np.exp(lam * sy) / (1.0 + (E @ ua))
        if log and a == 0:
            print(f"  {log}: first {m} windows in {time.time() - t0:.0f}s", flush=True)
    return kn, tilt, page


def quick(feat, n_omega, eps, rho, extra=None):
    """Development bits and EM weights per page-match length, floor and decay fixed."""
    a0 = (1 - eps) * feat["kn"] + eps / n_omega
    total, weights = 0.0, {}
    for k in range(4):
        m = feat["klen"] == k
        cols = [a0[m], feat["cache"][rho][m]] + ([feat["ind"][m]] if k > 0 else []) + ([extra[m]] if extra is not None else [])
        M = np.stack(cols, 1)
        weights[k] = e14.em(M)
        total += -np.log2(M @ weights[k]).sum()
    return total / feat["kn"].size, weights


def apply_extra(feat, n_omega, eps, rho, weights, extra):
    a0 = (1 - eps) * feat["kn"] + eps / n_omega
    q = np.zeros(feat["kn"].shape)
    for k in range(4):
        m = feat["klen"] == k
        cols = [a0[m], feat["cache"][rho][m]] + ([feat["ind"][m]] if k > 0 else []) + [extra[m]]
        q[m] = np.stack(cols, 1) @ weights[k]
    return -np.log2(q).reshape(-1)


def cached(path, make):
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return z["kn"], z["tilt"].item(), z["page"].item()
    kn, tilt, page = make()
    np.savez(str(path) + ".tmp.npz", kn=kn, tilt=np.array(tilt, dtype=object), page=np.array(page, dtype=object))
    Path(str(path) + ".tmp.npz").replace(path)
    return kn, tilt, page


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/page_image_protocol.md", anchors=A, lambdas=LAMBDAS, kappas=KAPPAS, sizes={})
    dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("dev", "test"))
    full = np.load(Z / "train.npy").astype(np.int64)
    art = np.load(Z / "test_article.npy")[1:]
    n_omega = len(np.load(Z / "counts.npy"))
    Wd, Wt = e14.windows(dev), e14.windows(test)
    seen = np.stack([(Wt[:, :j] == Wt[:, j : j + 1]).any(1) for j in range(1, CTX + 1)], 1).reshape(-1)
    for q in SIZES:
        if str(q) in res["sizes"]:
            continue
        c0 = time.process_time()
        train = full[: 2 ** q + 1]
        mem = RunMemory.build([train + 2], n_omega + 2).modified_kn(prune_orders=())
        fd, ft = e14.features(mem, dev), e14.features(mem, test)
        best = e14.fit(fd, n_omega)
        base = e14.apply(ft, best, n_omega)
        kn_cpu = time.process_time() - c0
        c0 = time.process_time()
        anchors, aidx, N, nh, uni = topic_counts(e14.windows(train), n_omega)
        count_cpu = time.process_time() - c0
        tables = {f"real{k:g}": table(N, nh, uni[anchors], k) for k in KAPPAS}
        table_bytes = int(tables[f"real{KAPPAS[0]:g}"].nbytes)
        del N
        control = q == SIZES[-1]
        if control:
            perm = np.random.default_rng(SEED).permutation(A)
            for k in KAPPAS:
                tables[f"shuffled{k:g}"] = np.ascontiguousarray(tables[f"real{k:g}"][:, perm])
        grid = [(name, lam) for name in tables for lam in LAMBDAS]
        c0 = time.process_time()
        knd, tilt_d, page_d = cached(CACHE / f"dev_{q}.npz", lambda: passes(mem, Wd, n_omega, aidx, anchors, tables, uni, grid, [g for g in grid if g[0].startswith("real")], log=f"2^{q} dev"))
        pos = fd["kn"] > 0  # a small memory gives some targets no probability at all; the floor covers them
        drift = float(np.abs(np.log2(knd[pos]) - np.log2(fd["kn"][pos])).max())
        assert drift < 1e-3 and float(knd[~pos].max(initial=0.0)) < 1e-12, drift  # the dense count memory is the one E14 scores
        dev_bits = {}
        for g in grid:
            dev_bits[g] = quick(dict(fd, kn=tilt_d[g]), n_omega, best["eps"], best["rho"])[0]
        pick = {kind: min((g for g in grid if g[0].startswith(kind)), key=lambda g: dev_bits[g]) for kind in (("real", "shuffled") if control else ("real",))}
        mix_dev = {g: quick(fd, n_omega, best["eps"], best["rho"], extra=page_d[g]) for g in page_d}
        mix_pick = min(mix_dev, key=lambda g: mix_dev[g][0])
        knt, tilt_t, page_t = cached(CACHE / f"test_{q}.npz", lambda: passes(mem, Wt, n_omega, aidx, anchors, {g[0]: tables[g[0]] for g in list(pick.values()) + [mix_pick]}, uni,
                                                                               list(pick.values()), [mix_pick], log=f"2^{q} test"))
        pass_cpu = time.process_time() - c0
        row = dict(training_characters=2 ** q, e14=float(base.mean()), eps=best["eps"], rho=best["rho"], dense_check_max_abs_bits=drift,
                   development_bits={f"{g[0]},{g[1]:g}": float(v) for g, v in dev_bits.items()}, development_bits_e14=float(best["dev_bits"]),
                   topic_table_bytes=table_bytes, topic_count_cpu_seconds=round(count_cpu, 1), count_memory_cpu_seconds=round(kn_cpu, 1), scoring_cpu_seconds=round(pass_cpu, 1))
        for kind, g in pick.items():
            fitted = e14.fit(dict(fd, kn=tilt_d[g]), n_omega)
            bits = e14.apply(dict(ft, kn=tilt_t[g]), fitted, n_omega)
            d = bits - base
            row[kind] = dict(table=g[0], lam=g[1], bits=float(bits.mean()), gain=float(-d.mean()), paired=boot(d, art[: len(d)], np.ones(len(d), bool)),
                             gain_target_seen_in_window=float(-d[seen].mean()), gain_target_new_in_window=float(-d[~seen].mean()), share_new=float((~seen).mean()))
            if kind == "real":
                np.savez_compressed(EVID / f"targets_2p{q}.npz", e14=base.astype(np.float32), page_image=bits.astype(np.float32), new_in_window=~seen)
        mb = apply_extra(ft, n_omega, best["eps"], best["rho"], mix_dev[mix_pick][1], page_t[mix_pick])
        row["mixture_form"] = dict(table=mix_pick[0], lam=mix_pick[1], bits=float(mb.mean()), gain=float((base - mb).mean()), paired=boot(mb - base, art[: len(mb)], np.ones(len(mb), bool)))
        res["sizes"][str(q)] = row
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "paired"}) for k, v in row.items() if k != "development_bits"}), flush=True)
        del mem, tables
    S = res["sizes"]
    top = S[str(SIZES[-1])]
    g = [S[str(q)]["real"]["gain"] for q in SIZES]
    res["decision"] = dict(pays=bool(top["real"]["paired"]["hi"] < 0), worth_having=bool(top["real"]["gain"] >= 0.02), grows_with_text=bool(g[2] > g[1] > g[0]),
                           attributable_to_images=bool(top["shuffled"]["gain"] <= 0.25 * top["real"]["gain"]),
                           mostly_on_new_targets=bool(top["real"]["gain_target_new_in_window"] * top["real"]["share_new"] > 0.5 * top["real"]["gain"]))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(gains=dict(zip(SIZES, g)), decision=res["decision"])))


if __name__ == "__main__":
    main()
