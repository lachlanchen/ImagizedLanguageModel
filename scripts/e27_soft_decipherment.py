"""E27 (references/soft_decipherment_protocol.md): read an old page as a substitution
cipher, with a hidden Markov model fitted by EM and shape as the prior on emissions.

Hidden state: the modern character. Observed: the sign. Transitions: the frozen
count memory's bigram distribution. Emissions P(sign | character) are re-estimated
from expected counts plus one pseudo-count of shape evidence per sign.
Writes references/evidence/e27_soft_decipherment/result.json.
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
from ilm.visual_lm.zh_hybrid import dense_kn  # noqa: E402
from prepare_evobc import ERAS  # noqa: E402
from summarize_e4 import boot  # noqa: E402
from train_cross_era import EraEncoder, embed  # noqa: E402

DATA, Z = ROOT / "data/evobc", ROOT / "data/zh_glyph"
E19 = ROOT / "references/evidence/e19_contextual_reading"
EVID = ROOT / "references/evidence/e27_soft_decipherment"
CACHE = ROOT / "data/e27"
TAU, K_SHAPE, K, ITERS, CHUNK, KAPPA = 0.07, 32, 128, 8, 32, 1.0


def main():
    torch.set_num_threads(2)
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    CACHE.mkdir(parents=True, exist_ok=True)
    cells, char, era = np.load(DATA / "cells.npy"), np.load(DATA / "char.npy").astype(np.int64), np.load(DATA / "era.npy")
    ok, fold = np.load(DATA / "modern_ok.npy"), np.load(DATA / "fold.npy")
    nonempty = cells.reshape(len(cells), -1).max(1) > 0
    chars = json.loads((DATA / "chars.json").read_text())
    omega = json.loads((Z / "omega.json").read_text())["omega"]
    n_omega = len(omega)
    oidx = {c: i for i, c in enumerate(omega)}
    in_omega = np.array([oidx.get(c, -1) for c in chars])
    face = np.load(Z / "glyphs.npy")
    from safetensors.torch import load_file

    enc = {}
    for half in (0, 1):
        enc[half] = EraEncoder().eval()
        enc[half].load_state_dict(load_file(ROOT / f"models/e17_cross_era/trained_on_half{half}.safetensors"))
    gal = {half: embed(enc[half], face) for half in (0, 1)}
    train_stream, test = np.load(Z / "train.npy").astype(np.int64), np.load(Z / "test.npy").astype(np.int64)
    art = np.load(Z / "test_article.npy")[1:]
    counts = np.load(Z / "counts.npy").astype(np.int64)
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream + 2], n_omega + 2).modified_kn(prune_orders=())
    modern_bits = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    e19 = json.loads((E19 / "result.json").read_text())
    frequent = np.argsort(-counts, kind="stable")
    Y = e14.windows(test)[:, 1:]  # (windows, 64) true characters
    y = Y.reshape(-1)
    res = dict(protocol="references/soft_decipherment_protocol.md", candidates=K, shape_candidates=K_SHAPE, iterations=ITERS, kappa=KAPPA, pages={})
    for e in (2, 5):
        t0 = time.time()
        first = {}
        for i in np.flatnonzero((era == e) & nonempty):
            c = int(char[i])
            if c not in first and in_omega[c] >= 0 and ok[c]:
                first[c] = i
        cs = np.array(sorted(first))
        img, tgt = cells[[first[c] for c in cs]], in_omega[cs]
        C = np.zeros((len(cs), n_omega), np.float32)
        for half in (0, 1):
            m = fold[cs] == half
            C[m] = (embed(enc[1 - half], img[m]) @ gal[1 - half].T).numpy()
        row_of = -np.ones(n_omega, np.int64)
        row_of[tgt] = np.arange(len(cs))
        beta = e19["pages"][ERAS[e]]["beta"]
        # candidates of each sign: nearest by shape, then the most frequent characters
        top = np.zeros((len(cs), K_SHAPE), np.int64)  # in blocks of rows: a full argsort of C does not fit beside the other jobs
        for a in range(0, len(cs), 256):
            blk = C[a : a + 256]
            part = np.argpartition(-blk, K_SHAPE, axis=1)[:, :K_SHAPE]
            top[a : a + 256] = np.take_along_axis(part, np.argsort(-np.take_along_axis(blk, part, 1), axis=1), 1)
        cand = np.zeros((len(cs), K), np.int64)
        for g in range(len(cs)):
            have = set(top[g].tolist())
            fill = [c for c in frequent[: K + K_SHAPE].tolist() if c not in have][: K - K_SHAPE]
            cand[g] = np.r_[top[g], fill]
        logit = beta / TAU * np.take_along_axis(C, cand, 1).astype(np.float64)
        prior = np.exp(logit - logit.max(1, keepdims=True))
        prior /= prior.sum(1, keepdims=True)
        cov = row_of[Y] >= 0  # (windows, 64)
        sign = np.where(cov, row_of[Y], 0)
        ceiling = float((cand[sign[cov]] == Y[cov][:, None]).any(1).mean())
        modern_count = np.bincount(Y[~cov], minlength=n_omega).astype(np.float64)
        # the characters that can occur as states, and the bigram table among them
        U = np.unique(np.r_[cand.reshape(-1), Y[~cov]])
        uidx = -np.ones(n_omega, np.int64)
        uidx[U] = np.arange(len(U))
        B = np.zeros((len(U), len(U)), np.float32)
        for a in range(0, len(U), 512):
            u = U[a : a + 512]
            ctx = np.stack([np.full(len(u), BOS), np.full(len(u), BOS), u + 2], 1)
            B[a : a + 512] = dense_kn(mem, ctx, n_omega)[:, U]
        uni = mem.unigram[2 : 2 + n_omega][U].astype(np.float64)
        states = np.zeros(Y.shape + (K,), np.int64)  # U-indices of the states at each position
        states[cov] = uidx[cand[sign[cov]]]
        states[~cov, 0] = uidx[Y[~cov]]
        n_win = len(Y)

        def emission_table(acc):
            num = acc + KAPPA * prior
            z = np.bincount(cand.reshape(-1), weights=num.reshape(-1), minlength=n_omega) + modern_count
            return num / np.maximum(z[cand], 1e-300)

        def e_step(emis, want_tokens=False):
            acc = np.zeros((len(cs), K))
            tok = np.zeros(Y.shape, np.int64) if want_tokens else None
            for a in range(0, n_win, CHUNK):
                st, cv, sg = states[a : a + CHUNK], cov[a : a + CHUNK], sign[a : a + CHUNK]
                n = len(st)
                em = np.zeros((n, 64, K))
                em[cv] = emis[sg[cv]]
                em[~cv, 0] = 1.0
                T = np.empty((n, 63, K, K), np.float32)
                for t in range(63):  # one step at a time keeps the index arrays small
                    T[:, t] = B[st[:, t, :, None], st[:, t + 1, None, :]]
                alpha = np.zeros((n, 64, K))
                x = em[:, 0] * uni[st[:, 0]]
                alpha[:, 0] = x / np.maximum(x.sum(1, keepdims=True), 1e-300)
                for t in range(1, 64):
                    x = em[:, t] * np.einsum("nj,njk->nk", alpha[:, t - 1], T[:, t - 1])
                    alpha[:, t] = x / np.maximum(x.sum(1, keepdims=True), 1e-300)
                beta_ = np.ones((n, K))
                gamma = np.zeros((n, 64, K))
                gamma[:, 63] = alpha[:, 63]
                for t in range(62, -1, -1):
                    beta_ = np.einsum("njk,nk->nj", T[:, t], em[:, t + 1] * beta_)
                    beta_ /= np.maximum(beta_.sum(1, keepdims=True), 1e-300)
                    x = alpha[:, t] * beta_
                    gamma[:, t] = x / np.maximum(x.sum(1, keepdims=True), 1e-300)
                rows, vals = sg[cv], gamma[cv]
                order = np.argsort(rows, kind="stable")
                rows, vals = rows[order], vals[order]
                cut = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
                acc[rows[cut]] += np.add.reduceat(vals, cut, axis=0)
                if want_tokens:
                    tok[a : a + CHUNK] = U[np.take_along_axis(st, gamma.argmax(2)[..., None], 2)[..., 0]]
            return acc, tok

        emis, log = emission_table(np.zeros((len(cs), K))), []
        for it in range(1, ITERS + 1):
            kept = CACHE / f"acc_{e}_{it}.npy"
            if kept.exists():
                acc = np.load(kept)
            else:
                acc, _ = e_step(emis)
                np.save(kept, acc)
            emis = emission_table(acc)
            choice = np.take_along_axis(cand, acc.argmax(1)[:, None], 1)[:, 0]
            seen = acc.sum(1) > 0
            sign_acc = float((choice[seen] == tgt[seen]).mean())
            tok_acc = float((choice[sign[cov]] == Y[cov]).mean())
            log.append(dict(iteration=it, signs_read_correctly=sign_acc, accuracy=tok_acc))
            print(ERAS[e], json.dumps(log[-1]), f"{time.time() - t0:.0f}s", flush=True)
        acc, tok = e_step(emis, want_tokens=True)
        choice = np.take_along_axis(cand, acc.argmax(1)[:, None], 1)[:, 0]
        unseen = acc.sum(1) == 0
        choice[unseen] = C[unseen].argmax(1)
        rec = np.arange(n_omega)
        rec[tgt] = choice
        hist = rec[test]
        okk = (hist[1:] == y).astype(float)
        start = (np.load(E19 / f"decoded_{ERAS[e]}.npy").astype(np.int64)[1:] == y).astype(float)
        covf = cov.reshape(-1)
        bits = e14.apply(canon.features(mem, hist, test), par, n_omega)
        res["pages"][ERAS[e]] = dict(
            beta=beta, signs=int(len(cs)), states=int(len(U)), ceiling=ceiling, e19_accuracy=float(start[covf].mean()),
            accuracy=float(okk[covf].mean()), token_posterior_accuracy=float((tok[cov] == Y[cov]).mean()),
            minus_e19=boot(okk - start, art[: len(y)], covf), bits=float(bits.mean()),
            minus_modern=boot(bits - modern_bits[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)), iterations=log)
        EVID.mkdir(parents=True, exist_ok=True)
        np.save(EVID / f"decoded_{ERAS[e]}.npy", hist.astype(np.int32))
        print(ERAS[e], json.dumps({k: v for k, v in res["pages"][ERAS[e]].items() if k not in ("iterations", "minus_e19", "minus_modern")}),
              "minus e19", res["pages"][ERAS[e]]["minus_e19"], "above modern", round(res["pages"][ERAS[e]]["minus_modern"]["mean"], 3), flush=True)
    s, c = res["pages"]["seal"], res["pages"]["clerical"]
    res["decisions"] = dict(soft_pooling_helps=bool(s["minus_e19"]["lo"] > 0 and c["minus_e19"]["lo"] > 0),
                            modern_memory_reads_seal_page=bool(s["minus_modern"]["mean"] < 1.0))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["decisions"]))


if __name__ == "__main__":
    main()
