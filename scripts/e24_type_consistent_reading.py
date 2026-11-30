"""E24 (references/type_consistent_reading_protocol.md): read an old page as a
decipherment. Every occurrence of a sign is read as the same character:

    score(c) = beta * s(x, c) / tau + sum over occurrences of log p(c | text read before)

Three rounds from E19's reading; nothing is trained or fitted.
Writes references/evidence/e24_type_consistent_reading/result.json.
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
from e19_contextual_reading import CTX, TAU, dense_at  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from ilm.visual_lm.zh_hybrid import CountBase  # noqa: E402
from prepare_evobc import ERAS  # noqa: E402
from summarize_e4 import boot  # noqa: E402
from train_cross_era import EraEncoder, embed  # noqa: E402

DATA, Z = ROOT / "data/evobc", ROOT / "data/zh_glyph"
E19 = ROOT / "references/evidence/e19_contextual_reading"
EVID = ROOT / "references/evidence/e24_type_consistent_reading"
CACHE = ROOT / "data/e24"
ROUNDS = 3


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
    train_stream, test = np.load(Z / "train.npy"), np.load(Z / "test.npy").astype(np.int64)
    art = np.load(Z / "test_article.npy")[1:]
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par["weights"] = {int(k): v for k, v in par["weights"].items()}
    mem = RunMemory.build([train_stream.astype(np.int64) + 2], len(omega) + 2).modified_kn(prune_orders=())
    base = CountBase(mem, len(omega), par)
    modern_bits = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    e19 = json.loads((E19 / "result.json").read_text())
    y = test[1:]
    Wy = e14.windows(test)
    res = dict(protocol="references/type_consistent_reading_protocol.md", rounds=ROUNDS, pages={})
    for e in (2, 5):
        first = {}
        for i in np.flatnonzero((era == e) & nonempty):
            c = int(char[i])
            if c not in first and in_omega[c] >= 0 and ok[c]:
                first[c] = i
        cs = np.array(sorted(first))
        img, tgt = cells[[first[c] for c in cs]], in_omega[cs]
        C = np.zeros((len(cs), len(omega)), np.float32)
        for half in (0, 1):
            m = fold[cs] == half
            C[m] = (embed(enc[1 - half], img[m]) @ gal[1 - half].T).numpy()
        row_of = -np.ones(len(omega), np.int64)
        row_of[tgt] = np.arange(len(cs))
        beta = e19["pages"][ERAS[e]]["beta"]
        cov = row_of[y] >= 0
        covered = row_of[Wy] >= 0
        hist = np.load(E19 / f"decoded_{ERAS[e]}.npy").astype(np.int64)
        start = (hist[1:] == y).astype(float)
        page = dict(beta=beta, signs=int(len(cs)), occurrences_per_sign_mean=float(cov.sum() / max((np.bincount(row_of[y][cov], minlength=len(cs)) > 0).sum(), 1)),
                    e19_accuracy=float(start[cov].mean()), rounds=[])
        t0 = time.time()
        for r in range(1, ROUNDS + 1):
            kept = CACHE / f"signs_{e}_{r}.npy"
            if kept.exists():
                choice = np.load(kept)
            else:
                Wh = e14.windows(hist)
                acc = np.zeros((len(cs), len(omega)), np.float32)
                for j in range(1, CTX + 1):
                    m = covered[:, j]
                    if not m.any():
                        continue
                    logp = np.log(np.maximum(dense_at(base, Wh, j)[m], 1e-30))
                    rows = row_of[Wy[m, j]]
                    order = np.argsort(rows, kind="stable")
                    rows, logp = rows[order], logp[order]
                    cut = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
                    acc[rows[cut]] += np.add.reduceat(logp, cut, axis=0)
                seen = np.bincount(row_of[y][cov], minlength=len(cs)) > 0
                choice = (acc + np.float32(beta / TAU) * C).argmax(1)
                choice[~seen] = C[~seen].argmax(1)  # a sign that never occurs on the page keeps its shape reading
                np.save(kept, choice)
            rec = np.arange(len(omega))
            rec[tgt] = choice
            hist = rec[test]
            okk = (hist[1:] == y).astype(float)
            bits = e14.apply(canon.features(mem, hist, test), par, len(omega))
            row = dict(round=r, accuracy=float(okk[cov].mean()), signs_read_correctly=float((choice == tgt).mean()),
                       minus_e19=boot(okk - start, art[: len(y)], cov), bits=float(bits.mean()),
                       minus_modern=boot(bits - modern_bits[: len(bits)], art[: len(bits)], np.ones(len(bits), bool)))
            page["rounds"].append(row)
            print(ERAS[e], json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("minus_e19", "minus_modern")}),
                  "above modern", round(row["minus_modern"]["mean"], 3), f"{time.time() - t0:.0f}s", flush=True)
        np.save(EVID / f"decoded_{ERAS[e]}.npy", hist.astype(np.int32))
        res["pages"][ERAS[e]] = page
    s, c = res["pages"]["seal"]["rounds"][-1], res["pages"]["clerical"]["rounds"][-1]
    res["decisions"] = dict(pooling_helps=bool(s["minus_e19"]["lo"] > 0 and c["minus_e19"]["lo"] > 0),
                            modern_memory_reads_seal_page=bool(s["minus_modern"]["mean"] < 1.0))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["decisions"]))


if __name__ == "__main__":
    main()
