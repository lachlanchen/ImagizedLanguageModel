"""E36 (references/suffix_memory_2p27_protocol.md): the copy memory over 2^27
characters, with the count tables of 2^26.

Writes references/evidence/e36_suffix_memory_2p27/result.json. The count features
and the suffix array's answers are kept on disk between restarts.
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
import e31_suffix_memory as e31  # noqa: E402
from ilm.suffix_memory import SuffixMemory  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID, CACHE = ROOT / "references/evidence/e36_suffix_memory_2p27", ROOT / "data/e36"
E31 = ROOT / "references/evidence/e31_suffix_memory"
Q_COUNTS, Q_COPY, LIMIT_GB = 26, 27, 9.0


def wait_for(gb):
    while next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable")) / 2 ** 20 < gb:
        time.sleep(30)


def pack(feat):
    return dict(kn=feat["kn"], ind=feat["ind"], klen=feat["klen"], **{f"cache_{r}": v for r, v in feat["cache"].items()})


def unpack(z):
    return dict(kn=z["kn"], ind=z["ind"], klen=z["klen"], cache={float(k[6:]): z[k] for k in z.files if k.startswith("cache_")})


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    EVID.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("dev", "test"))
    ext = np.load(Z / "train_extended.npy", mmap_mode="r")
    art = np.load(Z / "test_article.npy")[1:]
    n_omega = len(np.load(Z / "counts.npy"))
    kept, timing = CACHE / "count_features.npz", CACHE / "timing.json"
    t = json.loads(timing.read_text()) if timing.exists() else {}
    if not kept.exists():
        wait_for(9.5)
        c0 = time.process_time()
        n = 2 ** Q_COUNTS + 1
        books = [np.asarray(ext[a : min(a + e31.PIECE, n)]).astype(np.int64) + 2 for a in range(0, n, e31.PIECE)]
        kn = RunMemory.build_chunked(books, n_omega + 2, chunk=1).modified_kn(prune_orders=())
        del books
        fd, ft = e14.features(kn, dev), e14.features(kn, test)
        del kn
        np.savez(str(kept) + ".tmp.npz", **{f"d_{k}": v for k, v in pack(fd).items()}, **{f"t_{k}": v for k, v in pack(ft).items()})
        Path(str(kept) + ".tmp.npz").replace(kept)
        t.update(count_memory_cpu_seconds=round(time.process_time() - c0, 1), count_peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2))
        timing.write_text(json.dumps(t))
        print(json.dumps(t), flush=True)
        raise SystemExit("count features saved; run again for the suffix array (a fresh process keeps the peak memory honest)")
    z = np.load(kept)
    fd, ft = unpack({k[2:]: z[k] for k in z.files if k.startswith("d_")}), unpack({k[2:]: z[k] for k in z.files if k.startswith("t_")})
    best = e14.fit(fd, n_omega)
    par = dict(eps=best["eps"], rho=best["rho"])
    base = e31.fit_apply(fd, ft, par, n_omega)
    answers = CACHE / "copy_answers.npz"
    if not answers.exists():
        wait_for(9.5)
        c0 = time.process_time()
        mem = SuffixMemory(np.asarray(ext[: 2 ** Q_COPY + 1]).astype(np.int32), depth=e31.MAX_LEN + 2)
        sa_cpu, sa_bytes = time.process_time() - c0, mem.nbytes()
        c0 = time.process_time()
        ed, cd, _ = e31.expert(mem, *e31.contexts(dev))
        et, ct, lt = e31.expert(mem, *e31.contexts(test))
        del mem
        np.savez(str(answers) + ".tmp.npz", ed=ed, cd=cd, et=et, ct=ct, lt=lt)
        Path(str(answers) + ".tmp.npz").replace(answers)
        t.update(suffix_array_build_cpu_seconds=round(sa_cpu, 1), suffix_array_bytes=int(sa_bytes), query_cpu_seconds=round(time.process_time() - c0, 1),
                 suffix_peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2))
        timing.write_text(json.dumps(t))
    a = np.load(answers)
    ed, cd, et, ct, lt = a["ed"], a["cd"], a["et"], a["ct"], a["lt"]
    new = e31.fit_apply(fd, ft, par, n_omega, ed, cd, et, ct)
    before = np.load(E31 / "targets_2p26.npz")
    assert abs(float(before["e14"].mean()) - float(base.mean())) < 1e-4, (float(before["e14"].mean()), float(base.mean()))  # the same count system as E31's
    prev = before["suffix_memory"].astype(np.float64)
    ctf, ones = ct.reshape(-1), np.ones(len(base), bool)
    res = dict(protocol="references/suffix_memory_2p27_protocol.md", count_characters=2 ** Q_COUNTS, copy_characters=2 ** Q_COPY, e14=float(base.mean()),
               e31_at_2p26=float(prev.mean()), bits=float(new.mean()), eps=par["eps"], rho=par["rho"],
               minus_e14=boot(new - base, art[: len(base)], ones), minus_e31=boot(new - prev, art[: len(base)], ones),
               matched_share=float((ctf > 0).mean()), mean_match_length=float(lt[lt > 0].mean()),
               by_match={e31.NAMES[c]: dict(share=float((ctf == c).mean()), e14=float(base[ctf == c].mean()), bits=float(new[ctf == c].mean())) for c in range(len(e31.NAMES)) if (ctf == c).any()},
               **t)
    res["decision"] = dict(lead_still_grows=bool(res["bits"] <= 5.04), flattening=bool(5.04 < res["bits"] < res["e31_at_2p26"]), stopped=bool(res["bits"] >= res["e31_at_2p26"]),
                           matched_at_least_58=bool(res["matched_share"] >= 0.58), within_memory_ceiling=bool(max(t.get("count_peak_gb", 0), t.get("suffix_peak_gb", 0)) <= LIMIT_GB))
    np.savez_compressed(EVID / "targets.npz", e14=base.astype(np.float32), copy_2p27=new.astype(np.float32), match_length=lt.astype(np.int8))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "by_match"}))


if __name__ == "__main__":
    main()
