"""E31 (references/suffix_memory_protocol.md): corpus induction at every length from
4 to 24, from a suffix array of the training text, at 2^23 to 2^26 characters.

Writes references/evidence/e31_suffix_memory/result.json; each size is saved.
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.suffix_memory import SuffixMemory  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e31_suffix_memory"
MIN_LEN, MAX_LEN, PIECE, LIMIT_GB = 4, 24, 2 ** 21, 9.0
EDGES = [4, 5, 6, 8, 12, 16, 24]  # classes: none, 4, 5, 6-7, 8-11, 12-15, 16-23, 24
NAMES = ["none", "4", "5", "6-7", "8-11", "12-15", "16-23", "24"]


def contexts(stream):
    """(targets, 24) preceding symbols inside the target's window, nearest first."""
    W = e14.windows(stream)
    n = len(W)
    C = -np.ones((n, e14.CTX, MAX_LEN), np.int32)
    for k in range(1, MAX_LEN + 1):
        C[:, k - 1 :, k - 1] = W[:, : e14.CTX - k + 1]
    return C.reshape(-1, MAX_LEN), W[:, 1:].reshape(-1)


def expert(mem, ctx, y):
    length, count, follow = mem.longest(ctx, y, min_len=MIN_LEN)
    prob = np.where(count > 0, follow / np.maximum(count, 1), 0.0)
    cls = np.searchsorted(np.array(EDGES), length, side="right")
    return prob.reshape(-1, e14.CTX), cls.reshape(-1, e14.CTX).astype(np.int64), length


def comps(feat, par, n_omega, extra, cls, m):
    a0 = (1 - par["eps"]) * feat["kn"] + par["eps"] / n_omega
    cols = [a0[m], feat["cache"][par["rho"]][m]]
    if (feat["klen"][m] > 0).any():
        cols.append(feat["ind"][m])
    if extra is not None and (cls[m] > 0).any():
        cols.append(extra[m])
    return np.stack(cols, 1)


def fit_apply(fd, ft, par, n_omega, ed=None, cd=None, et=None, ct=None):
    nb = len(NAMES)
    jd = fd["klen"].astype(np.int64) * nb + (cd if ed is not None else 0)
    jt = ft["klen"].astype(np.int64) * nb + (ct if et is not None else 0)
    q = np.zeros(ft["kn"].shape)
    for c in np.unique(jt):
        mt, md = jt == c, jd == c
        if md.sum() < 50:  # too few development targets of this kind: use the page-only weights
            md = fd["klen"] == c // nb
            w = e14.em(comps(fd, par, n_omega, None, None, md))
            q[mt] = comps(ft, par, n_omega, None, None, mt)[:, : len(w)] @ w
        else:
            w = e14.em(comps(fd, par, n_omega, ed, cd, md))
            q[mt] = comps(ft, par, n_omega, et, ct, mt)[:, : len(w)] @ w
    return -np.log2(q).reshape(-1)


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(protocol="references/suffix_memory_protocol.md", sizes={})
    dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("dev", "test"))
    ext = np.load(Z / "train_extended.npy", mmap_mode="r")
    art = np.load(Z / "test_article.npy")[1:]
    n_omega = len(np.load(Z / "counts.npy"))
    cd_ctx, yd = contexts(dev)
    ct_ctx, yt = contexts(test)
    page = None
    for q in (23, 24, 25, 26):
        if str(q) in res["sizes"]:
            continue
        last = max([v["peak_memory_gb"] for v in res["sizes"].values()], default=3.0)
        if q > 23 and 1.8 * last > LIMIT_GB:
            res["stopped"] = f"2^{q} would need about {1.8 * last:.0f} GB, above the {LIMIT_GB:.0f} GB ceiling"
            break
        while next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable")) / 2 ** 20 < min(1.8 * last, 7.5) + 0.5:
            time.sleep(30)
        n = 2 ** q + 1
        c0 = time.process_time()
        books = [np.asarray(ext[a : min(a + PIECE, n)]).astype(np.int64) + 2 for a in range(0, n, PIECE)]
        kn = RunMemory.build_chunked(books, n_omega + 2, chunk=1).modified_kn(prune_orders=())
        del books
        if page is None:
            page = (e14.features(kn, dev), e14.features(kn, test))
        fd, ft = dict(page[0]), dict(page[1])
        fd["kn"], ft["kn"] = e14.kn_target_probs(kn, e14.windows(dev)), e14.kn_target_probs(kn, e14.windows(test))
        del kn
        best = e14.fit(fd, n_omega)
        par = dict(eps=best["eps"], rho=best["rho"])
        base = fit_apply(fd, ft, par, n_omega)
        kn_cpu = time.process_time() - c0
        c0 = time.process_time()
        mem = SuffixMemory(np.asarray(ext[:n]).astype(np.int32), depth=MAX_LEN + 2)
        sa_cpu, sa_bytes = time.process_time() - c0, mem.nbytes()
        c0 = time.process_time()
        ed, cd, _ = expert(mem, cd_ctx, yd)
        et, ct, lt = expert(mem, ct_ctx, yt)
        del mem
        new = fit_apply(fd, ft, par, n_omega, ed, cd, et, ct)
        ctf = ct.reshape(-1)
        row = dict(training_characters=2 ** q, e14=float(base.mean()), suffix_memory=float(new.mean()), gain=float((base - new).mean()),
                   paired=boot(new - base, art[: len(base)], np.ones(len(base), bool)), eps=par["eps"], rho=par["rho"],
                   matched_share=float((ctf > 0).mean()), mean_match_length=float(lt[lt > 0].mean()),
                   by_match={NAMES[c]: dict(share=float((ctf == c).mean()), e14=float(base[ctf == c].mean()), suffix_memory=float(new[ctf == c].mean()))
                             for c in range(len(NAMES)) if (ctf == c).any()},
                   suffix_array_build_cpu_seconds=round(sa_cpu, 1), suffix_array_bytes=int(sa_bytes), count_memory_cpu_seconds=round(kn_cpu, 1),
                   query_cpu_seconds=round(time.process_time() - c0, 1), peak_memory_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2))
        res["sizes"][str(q)] = row
        np.savez_compressed(EVID / f"targets_2p{q}.npz", e14=base.astype(np.float32), suffix_memory=new.astype(np.float32), match_length=lt.astype(np.int8))
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k not in ("by_match", "paired")}), flush=True)
    done = sorted(int(k) for k in res["sizes"])
    gains = [res["sizes"][str(k)]["gain"] for k in done]
    e29 = json.loads((ROOT / "references/evidence/e29_corpus_induction/result.json").read_text())
    res["minus_e29_at_2p23"] = res["sizes"]["23"]["suffix_memory"] - e29["bits"]["corpus_induction"] if 23 in done else None
    res["decision"] = dict(gain_keeps_growing=bool(done == [23, 24, 25, 26] and all(b > a for a, b in zip(gains, gains[1:]))),
                           at_least_0p15_at_2p26=bool(26 in done and res["sizes"]["26"]["gain"] >= 0.15))
    res["decision"]["lead_holds_at_scale"] = bool(all(res["decision"].values()))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(gains=dict(zip(done, gains)), decision=res["decision"], stopped=res.get("stopped"), minus_e29=res["minus_e29_at_2p23"])))


if __name__ == "__main__":
    main()
