"""E19 (references/contextual_reading_protocol.md): read a seal or clerical page with
the cross-era recogniser and the frozen count system combined by Bayes' rule.

    score(c) = beta * s(x, c) / tau + log p(c | own earlier reading)

Nothing is trained. beta is chosen on the development stream. Reading is greedy
and sequential; the windows are decoded in parallel and the pass is repeated
until the symbol carried from each window into the next no longer changes.
Writes references/evidence/e19_contextual_reading/result.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e12e_canonicalise as canon  # noqa: E402
import e14_counts_cache_induction as e14  # noqa: E402
from ilm.visual_lm.ptlm_memory import BOS, RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase, dense_kn  # noqa: E402
from prepare_evobc import ERAS  # noqa: E402
from summarize_e4 import boot  # noqa: E402
from train_cross_era import EraEncoder, embed  # noqa: E402

DATA = ROOT / "data/evobc"
Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e19_contextual_reading"
TAU, BETAS, CTX, MAX_PASSES, DEV_WINDOWS = 0.07, [0.25, 0.5, 1.0, 2.0, 4.0], 64, 4, 1024


def dense_at(base, D, j):
    """The E14 mixture over all characters for target j of every window, from D[:, :j]
    (the single-position form of CountBase.dense)."""
    n = len(D)
    S = D + 2
    ctx = np.stack([S[:, j - k] if j - k >= 0 else np.full(n, BOS) for k in (3, 2, 1)], 1)
    B = dense_kn(base.mem, ctx, base.n)
    B *= np.float32(1 - base.eps)
    B += np.float32(base.eps / base.n)
    k = np.zeros(n, np.int64)
    M = np.zeros((n, max(j - 1, 0)), bool)
    if j >= 2:
        m1 = D[:, 0 : j - 1] == D[:, j - 1 : j]
        M, k = m1.copy(), (m1.sum(1) > 0).astype(np.int64)
        if j >= 3:
            m2 = m1[:, 1:] & (D[:, 0 : j - 2] == D[:, j - 2 : j - 1])
            has = m2.sum(1) > 0
            M[has] = np.concatenate([np.zeros((n, 1), bool), m2], 1)[has]
            k[has] = 2
            if j >= 4:
                m3 = m2[:, 1:] & (D[:, 0 : j - 3] == D[:, j - 3 : j - 2])
                has = m3.sum(1) > 0
                M[has] = np.concatenate([np.zeros((n, 2), bool), m3], 1)[has]
                k[has] = 3
    wk = np.stack([np.pad(base.w[int(x)], (0, 3 - len(base.w[int(x)]))) for x in k])
    B *= wk[:, 0:1].astype(np.float32)
    wts = base.rho ** (j - 1 - np.arange(j)).astype(np.float64)
    wts /= wts.sum()
    rows = np.repeat(np.arange(n), j)
    np.add.at(B, (rows, D[:, :j].reshape(-1)), (wk[:, 1:2] * wts[None]).reshape(-1).astype(np.float32))
    if j >= 2:
        cnt = M.sum(1)
        a, i = np.nonzero(M)
        np.add.at(B, (a, D[a, i + 1]), (wk[a, 2] / cnt[a]).astype(np.float32))
    return B


def read(base, truth, shape_rec, C, row_of, beta, use_shape=True, true_history=False, windows=None, log=None):
    """Greedy reading of a stream. Returns the decoded stream and the number of passes."""
    hist = shape_rec[truth].copy()
    Wy = e14.windows(truth)
    if windows:
        Wy = Wy[:windows]
    n = len(Wy)
    covered = row_of[Wy] >= 0
    for p in range(1, MAX_PASSES + 1):
        Wh = e14.windows(hist)[:n]
        D = Wy.copy() if true_history else Wh.copy()
        out = Wy.copy()
        for j in range(1, CTX + 1):
            t0 = time.time()
            score = np.log(np.maximum(dense_at(base, D, j), 1e-30))
            m = covered[:, j]
            if use_shape and m.any():
                score[m] += np.float32(beta / TAU) * C[row_of[Wy[m, j]]]
            dec = Wy[:, j].copy()
            dec[m] = score[m].argmax(1)
            out[:, j] = dec
            if not true_history:
                D[:, j] = dec
            if log and j in (1, 2, 32) and p == 1:
                print(f"  {log} step {j}: {time.time() - t0:.2f}s", flush=True)
        new = hist.copy()
        new[1 : 1 + n * CTX] = out[:, 1:].reshape(-1)
        moved = int((new[: n * CTX + 1 : CTX][1:n] != hist[: n * CTX + 1 : CTX][1:n]).sum())  # carried symbols that changed
        hist = new
        if true_history or moved == 0:
            return hist, p, moved
    return hist, MAX_PASSES, moved


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    cells, char, era = np.load(DATA / "cells.npy"), np.load(DATA / "char.npy").astype(np.int64), np.load(DATA / "era.npy")
    ok, fold = np.load(DATA / "modern_ok.npy"), np.load(DATA / "fold.npy")
    nonempty = cells.reshape(len(cells), -1).max(1) > 0
    chars = json.loads((DATA / "chars.json").read_text())
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    oidx = {c: i for i, c in enumerate(omega)}
    in_omega = np.array([oidx.get(c, -1) for c in chars])
    face = np.load(Z / "glyphs.npy")
    from safetensors.torch import load_file

    enc = {}
    for half in (0, 1):
        enc[half] = EraEncoder().eval()
        enc[half].load_state_dict(load_file(ROOT / f"models/e17_cross_era/trained_on_half{half}.safetensors"))
    gal = {half: embed(enc[half], face) for half in (0, 1)}
    train_stream, test, dev = np.load(Z / "train.npy"), np.load(Z / "test.npy").astype(np.int64), np.load(Z / "dev.npy").astype(np.int64)
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream.astype(np.int64) + 2], len(omega) + 2).modified_kn(prune_orders=())
    base = CountBase(mem, len(omega), par)
    modern_bits = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    # check: with the true history the dense prior reproduces E14's frozen target bits
    Wt = e14.windows(test)[:64]
    chk = np.stack([-np.log2(dense_at(base, Wt, j)[np.arange(64), Wt[:, j]]) for j in range(1, CTX + 1)], 1).reshape(-1)
    drift = float(np.abs(chk - modern_bits[: len(chk)]).max())
    assert drift < 1e-3, drift
    res = dict(protocol="references/contextual_reading_protocol.md", tau=TAU, betas=BETAS, prior_check_max_abs_bits=drift,
               dev_targets_for_beta=DEV_WINDOWS * CTX, pages={})
    for e in (2, 5):
        first = {}
        for i in np.flatnonzero((era == e) & nonempty):
            c = int(char[i])
            if c not in first and in_omega[c] >= 0 and ok[c]:
                first[c] = i
        cs = np.array(sorted(first))
        img = cells[[first[c] for c in cs]]
        tgt = in_omega[cs]
        C = np.zeros((len(cs), len(omega)), np.float32)
        for half in (0, 1):
            m = fold[cs] == half
            C[m] = (embed(enc[1 - half], img[m]) @ gal[1 - half].T).numpy()
        row_of = -np.ones(len(omega), np.int64)
        row_of[tgt] = np.arange(len(cs))
        shape_rec = np.arange(len(omega))
        shape_rec[tgt] = C.argmax(1)
        page = dict(characters_rerendered=int(len(cs)), dev={})
        t0 = time.time()
        best = None
        cache = ROOT / "data/e19"  # finished parts are kept: the machine restarts without notice
        dev_file = cache / f"dev_{e}.json"
        dev_done = json.loads(dev_file.read_text()) if dev_file.exists() else {}
        for beta in BETAS:
            if str(beta) not in dev_done:
                h, passes, moved = read(base, dev, shape_rec, C, row_of, beta, windows=DEV_WINDOWS, log=f"{ERAS[e]} dev beta={beta}" if best is None else None)
                n = DEV_WINDOWS * CTX
                cov = row_of[dev[1 : n + 1]] >= 0
                dev_done[str(beta)] = dict(accuracy=float((h[1 : n + 1][cov] == dev[1 : n + 1][cov]).mean()), passes=passes, carried_still_changing=moved)
                dev_file.write_text(json.dumps(dev_done))
            page["dev"][str(beta)] = dev_done[str(beta)]
            acc, passes, moved = (dev_done[str(beta)][k] for k in ("accuracy", "passes", "carried_still_changing"))
            print(ERAS[e], "dev beta", beta, round(acc, 4), passes, moved, f"{time.time() - t0:.0f}s", flush=True)
            if best is None or acc > best[0]:
                best = (acc, beta)
        beta = best[1]
        page["beta"] = beta
        y = test[1:]
        cov = row_of[y] >= 0
        readers = {}
        for name, kw in (("shape_and_context", dict()), ("context_alone", dict(use_shape=False)), ("shape_and_context_true_history", dict(true_history=True))):
            kept = cache / f"read_{e}_{name}.npz"
            if kept.exists():
                z = np.load(kept)
                h, passes, moved = z["h"], int(z["passes"]), int(z["moved"])
            else:
                h, passes, moved = read(base, test, shape_rec, C, row_of, beta, **kw)
                np.savez(kept, h=h, passes=passes, moved=moved)
            readers[name] = h
            page[name] = dict(accuracy=float((h[1:][cov] == y[cov]).mean()), passes=passes, carried_still_changing=moved)
            print(ERAS[e], name, page[name], f"{time.time() - t0:.0f}s", flush=True)
        readers["shape_alone"] = shape_rec[test]
        page["shape_alone"] = dict(accuracy=float((readers["shape_alone"][1:][cov] == y[cov]).mean()))
        page["share_of_test_tokens_rerendered"] = float(cov.mean())
        ok3 = (readers["shape_and_context"][1:] == y).astype(float)
        for other in ("shape_alone", "context_alone"):
            page[f"shape_and_context_minus_{other}"] = boot(ok3 - (readers[other][1:] == y).astype(float), art[: len(y)], cov)
        for name in ("shape_and_context", "context_alone", "shape_alone"):
            bits = e14.apply(canon.features(mem, readers[name], test), par, len(omega))
            page[name]["bits"] = float(bits.mean())
            page[name]["minus_modern"] = boot(bits - modern_bits[: len(bits)], art[: len(bits)], np.ones(len(bits), bool))
        page["modern_page_bits"] = float(modern_bits.mean())
        res["pages"][ERAS[e]] = page
        np.save(EVID / f"decoded_{ERAS[e]}.npy", readers["shape_and_context"].astype(np.int32)) if EVID.exists() else None
    s, c = res["pages"]["seal"], res["pages"]["clerical"]
    res["decisions"] = dict(
        context_reads_what_shape_cannot=bool(all(p[f"shape_and_context_minus_{o}"]["lo"] > 0 for p in (s, c) for o in ("shape_alone", "context_alone"))),
        modern_memory_reads_seal_page=bool(s["shape_and_context"]["minus_modern"]["mean"] < 1.0))
    EVID.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(res["decisions"]))


if __name__ == "__main__":
    main()
