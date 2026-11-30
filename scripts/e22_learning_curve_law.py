"""E22 (references/learning_curve_law_protocol.md): count memories built from 2^24
to 2^27 characters, against the power-law prediction fixed from 2^18 to 2^23.

The training stream of E4 is continued in the same article order, skipping the
test articles and the articles of the development stream. Memories are built in
chunks to bound memory; the 2^23 build is repeated the same way as a check
against E14c's registered 6.078 bits. One size per invocation is finished and
saved before the next starts, so a restart loses at most one build.
Writes references/evidence/e22_learning_curve_law/result.json.
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from prepare_zh_glyph import N_TEST, N_TRAIN, SHARD, is_test  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e22_learning_curve_law"
PREDICTED = {24: 5.821, 25: 5.599, 26: 5.413, 27: 5.257}
FIT = dict(h=4.447, A=3.953, gamma=0.254)
TOLERANCE, PIECE, MEMORY_LIMIT_GB = 0.10, 2 ** 21, 9.0


def extended_stream(need):
    """train.npy followed by the later training-pool articles, as ids over Omega."""
    path = Z / "train_extended.npy"
    if path.exists():
        s = np.load(path, mmap_mode="r")
        if len(s) >= need:
            return s
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    table = np.zeros(0x110000, np.int32)  # unknown characters map to 0, as in the development stream
    for i, c in enumerate(omega):
        if len(c) == 1:
            table[ord(c)] = i
    base = np.load(Z / "train.npy").astype(np.int32)
    n_tr = n_dev = got = 0
    parts = [base]
    want = need - len(base)
    for batch in pq.ParquetFile(SHARD).iter_batches(batch_size=256, columns=["id", "text"]):
        for r in batch.to_pylist():
            if is_test(r["id"]):
                continue
            t = r["text"] + "\n"
            if n_tr <= N_TRAIN:
                n_tr += len(t)
                continue
            if n_dev <= N_TEST:
                n_dev += len(t)
                continue
            parts.append(table[np.frombuffer(t.encode("utf-32-le"), np.uint32)])
            got += len(t)
        if got >= want:
            break
    s = np.concatenate(parts)[:need]
    np.save(path, s)
    return s


def main():
    EVID.mkdir(parents=True, exist_ok=True)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    partial = EVID / "partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else dict(
        protocol="references/learning_curve_law_protocol.md", fit=FIT, predicted={str(k): v for k, v in PREDICTED.items()}, sizes={})
    stream = extended_stream(2 ** 27 + 1)
    res["stream_characters"] = int(len(stream))
    test = np.load(Z / "test.npy").astype(np.int64)
    n_omega = len(np.load(Z / "counts.npy"))
    Wt = e14.windows(test)
    Wd = e14.windows(np.load(Z / "dev.npy").astype(np.int64))
    for p in (23, 24, 25, 26, 27):
        if str(p) in res["sizes"]:
            continue
        n = 2 ** p + 1
        if len(stream) < n:
            res["stopped"] = f"the shard holds only {len(stream)} training characters"
            break
        # wait for room rather than push the machine out of memory: a build about doubles the previous peak
        last = max([v["peak_memory_gb"] for v in res["sizes"].values()], default=1.0)
        if p > 23 and 1.8 * last > MEMORY_LIMIT_GB:  # the registered ceiling: stop at the largest size that fits
            res["stopped"] = (f"2^{p} would need about {1.8 * last:.0f} GB, above the registered {MEMORY_LIMIT_GB:.0f} GB ceiling "
                              f"(2^{p - 1} peaked at {last:.2f} GB)")
            break
        for _ in range(90):
            avail = next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable")) / 2 ** 20
            if avail >= 1.4 * last + 1.0:
                break
            time.sleep(60)
        else:
            res["stopped"] = f"not enough free memory for 2^{p} (needs about {2.4 * last:.1f} GB)"
            break
        c0, t0 = time.process_time(), time.time()
        books = [np.asarray(stream[a : min(a + PIECE, n)]).astype(np.int64) + 2 for a in range(0, n, PIECE)]
        try:
            mem = RunMemory.build_chunked(books, n_omega + 2, chunk=1).modified_kn(prune_orders=())
        except MemoryError:
            res["stopped"] = f"out of memory building 2^{p}"
            break
        build_cpu = time.process_time() - c0
        # the floor against unseen characters is chosen on the development stream, as in E14c
        pd, pt = e14.kn_target_probs(mem, Wd), e14.kn_target_probs(mem, Wt)
        eps = min(e14.EPS, key=lambda e: -np.log2((1 - e) * pd + e / n_omega).mean())
        bits = -np.log2((1 - eps) * pt + eps / n_omega).reshape(-1)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        row = dict(training_characters=2 ** p, bits=float(bits.mean()), eps=eps, build_cpu_seconds=round(build_cpu, 1),
                   build_wall_seconds=round(time.time() - t0, 1), table_bytes=int(mem.model_nbytes()), peak_memory_gb=round(peak, 2))
        if p in PREDICTED:
            row["predicted"] = PREDICTED[p]
            row["error"] = row["bits"] - PREDICTED[p]
        else:
            row["registered_e14c"] = 6.078
        res["sizes"][str(p)] = row
        np.save(EVID / f"targets_2p{p}.npy", bits.astype(np.float32))
        partial.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(row), flush=True)
        if p == 27 or peak > MEMORY_LIMIT_GB:
            # secondary: the full count system at the largest size that fitted
            dev = np.load(Z / "dev.npy").astype(np.int64)
            par = e14.fit(e14.features(mem, dev), n_omega)
            full = e14.apply(e14.features(mem, test), par, n_omega)
            res["full_system_at_largest"] = dict(training_characters=2 ** p, bits=float(full.mean()), eps=par["eps"], rho=par["rho"])
            if peak > MEMORY_LIMIT_GB and p < 27:
                res["stopped"] = f"memory limit reached after 2^{p} ({peak:.1f} GB)"
            break
        del mem, books
    done = [p for p in PREDICTED if str(p) in res["sizes"]]
    if "stopped" in res and "full_system_at_largest" not in res and done:
        # secondary: the full count system at the largest size that fitted (the memory is rebuilt)
        p = max(done)
        n = 2 ** p + 1
        while next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable")) / 2 ** 20 < res["sizes"][str(p)]["peak_memory_gb"] + 1.0:
            time.sleep(60)
        books = [np.asarray(stream[a : min(a + PIECE, n)]).astype(np.int64) + 2 for a in range(0, n, PIECE)]
        mem = RunMemory.build_chunked(books, n_omega + 2, chunk=1).modified_kn(prune_orders=())
        del books
        dev = np.load(Z / "dev.npy").astype(np.int64)
        c0 = time.process_time()
        par = e14.fit(e14.features(mem, dev), n_omega)
        full = e14.apply(e14.features(mem, test), par, n_omega)
        res["full_system_at_largest"] = dict(training_characters=2 ** p, bits=float(full.mean()), eps=par["eps"], rho=par["rho"],
                                             fit_and_score_cpu_seconds=round(time.process_time() - c0, 1))
        np.save(EVID / f"targets_full_system_2p{p}.npy", full.astype(np.float32))
        partial.write_text(json.dumps(res, indent=1) + "\n")
    if "stopped" in res or len(done) == len(PREDICTED):
        errs = {str(p): res["sizes"][str(p)]["error"] for p in done}
        res["errors"] = errs
        res["decision"] = ("the law extrapolates" if len(done) == len(PREDICTED) and all(abs(e) <= TOLERANCE for e in errs.values())
                           else "it bends" if any(abs(e) > TOLERANCE for e in errs.values()) else "within tolerance at the sizes that fitted")
        if len(done) >= 2:
            from scipy.optimize import least_squares

            xs = np.array([18, 19, 20, 21, 22, 23] + done, float)
            ys = np.array([8.416, 7.722, 7.248, 6.786, 6.404, 6.078] + [res["sizes"][str(p)]["bits"] for p in done])
            fit = least_squares(lambda q: q[0] + q[1] * 2.0 ** (-q[2] * (xs - 18)) - ys, [4.4, 4.0, 0.25], bounds=([0, 0, 0.01], [8, 20, 2]))
            res["refit"] = dict(h=float(fit.x[0]), A=float(fit.x[1]), gamma=float(fit.x[2]), rmse=float(np.sqrt((fit.fun ** 2).mean())))
        out.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: v for k, v in res.items() if k != "sizes"}), flush=True)


if __name__ == "__main__":
    main()
