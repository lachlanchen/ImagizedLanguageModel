"""E29 (references/corpus_induction_protocol.md): exact-match copying from the whole
training text at lengths 4 to 12, added to the E14 count system.

Writes references/evidence/e29_corpus_induction/result.json.
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.visual_lm import ptlm_memory as pm  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e29_corpus_induction"
LENS = [4, 5, 6, 8, 10, 12]
P = np.uint64(0x9E3779B97F4A7C15)


def mix(h):
    h = h ^ (h >> np.uint64(31))
    h = h * np.uint64(0xBF58476D1CE4E5B9)
    return (h ^ (h >> np.uint64(29))).view(np.int64)


def corpus_tables(s):
    """For each length k: counts of what followed every k-character context of the text."""
    s1 = s.astype(np.uint64) + np.uint64(1)
    h = np.zeros(len(s), np.uint64)
    tables = {}
    for k in range(1, max(LENS) + 1):
        prev = np.zeros(len(s), np.uint64)
        prev[k:] = s1[:-k]
        h = h * P + prev
        if k in LENS:
            c, yy, n = pm._unique_pairs(mix(h[k:]), s[k:].astype(np.int64))
            tables[k] = pm._Table(c, yy, n)
    return tables


def corpus_expert(tables, stream):
    """Target probability under the longest corpus match, and the class of that match
    (0 = none, 1.. = index into LENS + 1). Contexts come from the 64-character window."""
    W = e14.windows(stream)
    n = len(W)
    s1 = W.astype(np.uint64) + np.uint64(1)
    h = np.zeros((n, e14.CTX + 1), np.uint64)
    prob, cls = np.zeros((n, e14.CTX)), np.zeros((n, e14.CTX), np.int8)
    hashes = {}
    for k in range(1, max(LENS) + 1):
        prev = np.zeros((n, e14.CTX + 1), np.uint64)
        prev[:, k:] = s1[:, :-k]
        h = h * P + prev
        if k in LENS:
            hashes[k] = mix(h)
    for idx, k in reversed(list(enumerate(LENS, 1))):
        t = tables[k]
        key, y = hashes[k][:, k:], W[:, k:]  # targets j = k..64
        r, found = t.find(key.reshape(-1))
        c = t.pair_count(r, found, y.reshape(-1)).reshape(key.shape)
        tot = t.total[r].reshape(key.shape)
        found = found.reshape(key.shape)
        free = found & (cls[:, k - 1 :] == 0)
        prob[:, k - 1 :][free] = c[free] / np.maximum(tot[free], 1)
        cls[:, k - 1 :][free] = idx
    return prob, cls


def joint(feat, mclass):
    return feat["klen"].astype(np.int64) * (len(LENS) + 1) + mclass


def comps(feat, par, n_omega, extra, mclass, m):
    a0 = (1 - par["eps"]) * feat["kn"] + par["eps"] / n_omega
    cols = [a0[m], feat["cache"][par["rho"]][m]]
    if (feat["klen"][m] > 0).any():
        cols.append(feat["ind"][m])
    if extra is not None and (mclass[m] > 0).any():
        cols.append(extra[m])
    return np.stack(cols, 1)


def fit_apply(fd, ft, par, n_omega, ed=None, md=None, et=None, mt=None):
    jd = joint(fd, md) if ed is not None else fd["klen"].astype(np.int64)
    jt = joint(ft, mt) if et is not None else ft["klen"].astype(np.int64)
    q = np.zeros(ft["kn"].shape)
    for c in np.unique(jt):
        mtst = jt == c
        mdev = jd == c
        if mdev.sum() < 50:  # too few development targets of this kind: fall back to the page-only class
            mdev = fd["klen"] == (c // (len(LENS) + 1) if ed is not None else c)
            A = comps(fd, par, n_omega, None, None, mdev)
            w = e14.em(A)
            q[mtst] = comps(ft, par, n_omega, None, None, mtst)[:, : len(w)] @ w
            continue
        w = e14.em(comps(fd, par, n_omega, ed, md, mdev))
        q[mtst] = comps(ft, par, n_omega, et, mt, mtst)[:, : len(w)] @ w
    return -np.log2(q).reshape(-1)


def run(train, dev, test, n_omega, par=None):
    mem = pm.RunMemory.build([train + 2], n_omega + 2).modified_kn(prune_orders=())
    fd, ft = e14.features(mem, dev), e14.features(mem, test)
    if par is None:
        best = e14.fit(fd, n_omega)
        par = dict(eps=best["eps"], rho=best["rho"])
    tables = corpus_tables(train)
    ed, md = corpus_expert(tables, dev)
    et, mt = corpus_expert(tables, test)
    base = fit_apply(fd, ft, par, n_omega)
    new = fit_apply(fd, ft, par, n_omega, ed, md, et, mt)
    return base, new, mt.reshape(-1), par


def main():
    out_path = EVID / "result.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    c0 = time.process_time()
    dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("dev", "test"))
    ext = np.load(Z / "train_extended.npy", mmap_mode="r")
    art = np.load(Z / "test_article.npy")[1:]
    n_omega = len(np.load(Z / "counts.npy"))
    frozen = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    train = np.asarray(ext[: 2 ** 23 + 1]).astype(np.int64)
    base, new, mt, par = run(train, dev, test, n_omega, dict(eps=frozen["eps"], rho=frozen["rho"]))
    frozen_bits = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    names = ["none"] + [str(k) for k in LENS]
    res = dict(protocol="references/corpus_induction_protocol.md", lengths=LENS, eps=par["eps"], rho=par["rho"],
               refit_reproduces_e14_max_abs_bits=float(np.abs(base - frozen_bits[: len(base)]).max()),
               bits=dict(e14=float(base.mean()), corpus_induction=float(new.mean())),
               paired=boot(new - base, art[: len(base)], np.ones(len(base), bool)),
               by_corpus_match={names[c]: dict(share=float((mt == c).mean()), e14=float(base[mt == c].mean()), corpus_induction=float(new[mt == c].mean()))
                                for c in range(len(names)) if (mt == c).any()})
    print(json.dumps({k: v for k, v in res.items() if k != "protocol"}), flush=True)
    EVID.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EVID / "targets.npz", e14=base.astype(np.float32), corpus_induction=new.astype(np.float32), match=mt.astype(np.int8))
    curve = []
    for q in list(range(18, 24)) + [24, 25]:
        if q > 23 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20 * 2 ** (q - 23) > 7.0:
            res["stopped"] = f"2^{q} would exceed the memory ceiling"
            break
        tr = np.asarray(ext[: 2 ** q + 1]).astype(np.int64)
        b, nw, m, pq = run(tr, dev, test, n_omega)
        curve.append(dict(log2_characters=q, e14=float(b.mean()), corpus_induction=float(nw.mean()), matched_share=float((m > 0).mean()),
                          matched_6_or_more=float((m >= 3).mean()), peak_memory_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)))
        print(json.dumps(curve[-1]), flush=True)
        (EVID / "partial_curve.json").write_text(json.dumps(curve, indent=1) + "\n")
    res["learning_curve"] = curve
    xs = np.array([c["log2_characters"] for c in curve], float)
    res["power_law"] = {}
    for name in ("e14", "corpus_induction"):
        ys = np.array([c[name] for c in curve])
        f = least_squares(lambda t: t[0] + t[1] * 2.0 ** (-t[2] * (xs - 18)) - ys, [4.4, 4.0, 0.25], bounds=([0, 0, 0.01], [8, 20, 2]))
        res["power_law"][name] = dict(h=float(f.x[0]), A=float(f.x[1]), gamma=float(f.x[2]), rmse=float(np.sqrt((f.fun ** 2).mean())))
    gain = {c["log2_characters"]: c["corpus_induction"] - c["e14"] for c in curve}
    res["gain_by_size"] = {str(k): v for k, v in gain.items()}
    res["decision"] = dict(pays=bool(res["paired"]["hi"] < 0), worth_having=bool(res["paired"]["hi"] < 0 and res["paired"]["mean"] <= -0.02),
                           exponent_rises=bool(gain[23] < gain[18] and gain[23] < gain[20]
                                               and res["power_law"]["corpus_induction"]["gamma"] > res["power_law"]["e14"]["gamma"]))
    res["cpu_seconds"] = round(time.process_time() - c0, 1)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("decision", "power_law", "gain_by_size", "cpu_seconds")}))


if __name__ == "__main__":
    main()
