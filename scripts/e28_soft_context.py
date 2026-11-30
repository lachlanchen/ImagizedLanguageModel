"""E28 (references/soft_context_protocol.md): a count memory whose contexts are read
by meaning class and whose target is the exact character, added to the E14 system.

Writes references/evidence/e28_soft_context/result.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e14_counts_cache_induction as e14  # noqa: E402
from e23_shape_classes import apply, fit  # noqa: E402
from e26_meaning_classes import KM, SEED, class_map  # noqa: E402
from ilm import meaning_image as mi  # noqa: E402
from ilm.visual_lm import ptlm_memory as pm  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e28_soft_context"


def soft_memory(cls_stream, char_stream, vocab):
    """Kneser-Ney tables with class identities in the context positions and the
    character as the target (the body of RunMemory.build with two streams)."""
    m = pm.RunMemory(0.75)
    sc = np.concatenate([np.full(3, pm.BOS), cls_stream + 2]).astype(np.int64)
    st = np.concatenate([np.full(3, pm.BOS), char_stream + 2]).astype(np.int64)
    i = np.arange(3, len(sc))
    w0, w1, w2, y = sc[i - 3], sc[i - 2], sc[i - 1], st[i]
    m.tokens, m.vocab_size = int(len(i)), int(vocab)
    u4c, u4y, c4 = pm._unique_pairs(pm._pack([w0, w1, w2]), y)
    m.t4 = pm._Table(u4c, u4y, c4)
    m.best4 = m._best(m.t4)
    m.rule3 = m.rule2 = m.best4
    raw1 = np.bincount(y, minlength=vocab).astype(np.int64)
    m.unigram_raw = raw1
    u3c, u3y, c3 = pm._unique_pairs(u4c & ((1 << (2 * pm.SHIFT)) - 1), u4y)
    m.t3 = pm._Table(u3c, u3y, c3)
    u2c, u2y, c2 = pm._unique_pairs(u3c & pm.MASK21, u3y)
    m.t2 = pm._Table(u2c, u2y, c2)
    cont1 = np.bincount(u2y, minlength=vocab).astype(np.int64)
    m.unigram = cont1 / cont1.sum()
    m.top_unigram = np.argsort(-raw1)[:32].astype(np.int32)
    return m.modified_kn(prune_orders=())


def soft_probs(mem, cls, stream):
    W = e14.windows(stream)
    S = cls[W] + 2
    out = np.zeros((len(W), e14.CTX))
    for j in range(1, e14.CTX + 1):
        cols = [S[:, j - k] if j - k >= 0 else np.full(len(W), pm.BOS) for k in (3, 2, 1)]
        out[:, j - 1] = mem.prob(np.stack(cols, 1), W[:, j] + 2)
    return out


def run(train, dev, test, n_omega, par=None):
    counts = np.bincount(train, minlength=n_omega)
    mem = pm.RunMemory.build([train + 2], n_omega + 2).modified_kn(prune_orders=())
    fd, ft = e14.features(mem, dev), e14.features(mem, test)
    if par is None:
        best = e14.fit(fd, n_omega)
        par = dict(eps=best["eps"], rho=best["rho"])
    img, has, _, _ = mi.images(train, n_omega)
    k = min(KM, max(2, int(has.sum()) // 4))
    labels = mi.kmeans(img[has], k, seed=SEED)
    out = {}
    for name, lab in (("e14", None), ("soft_context", labels), ("shuffled_context", labels[np.random.default_rng(SEED).permutation(len(labels))])):
        ed = et = None
        if lab is not None:
            cls, n_cls = class_map(lab, has, n_omega)
            sm = soft_memory(cls[train], train, max(n_cls, n_omega) + 2)
            ed, et = soft_probs(sm, cls, dev), soft_probs(sm, cls, test)
        w = fit(fd, ed, par, n_omega)
        out[name] = apply(ft, et, par, w, n_omega)
        if name == "soft_context":
            out["weights"] = {str(a): [float(x) for x in b] for a, b in w.items()}
    return out, par, counts


def main():
    out_path = EVID / "result.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    c0 = time.process_time()
    train, dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "dev", "test"))
    art = np.load(Z / "test_article.npy")[1:]
    n_omega = len(np.load(Z / "counts.npy"))
    frozen = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    bits, par, counts = run(train, dev, test, n_omega, dict(eps=frozen["eps"], rho=frozen["rho"]))
    weights = bits.pop("weights")
    y = e14.windows(test)[:, 1:].reshape(-1)
    seen = counts[y]
    masks = dict(all=np.ones(len(y), bool), under_10=seen < 10, seen_10_99=(seen >= 10) & (seen <= 99), seen_100_999=(seen >= 100) & (seen <= 999),
                 at_least_1000=seen >= 1000)
    res = dict(protocol="references/soft_context_protocol.md", clusters=KM, eps=par["eps"], rho=par["rho"], mixture_weights_by_match_length=weights,
               bits={n: {m: float(b[v].mean()) for m, v in masks.items()} for n, b in bits.items()}, paired={})
    for a, b in (("soft_context", "e14"), ("shuffled_context", "e14"), ("soft_context", "shuffled_context")):
        res["paired"][f"{a}_minus_{b}"] = {m: boot(bits[a] - bits[b], art[: len(y)], v) for m, v in masks.items()}
    print(json.dumps({k: {m: round(v[m]["mean"], 4) for m in v} for k, v in res["paired"].items()}), flush=True)
    EVID.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EVID / "targets.npz", **{n: b.astype(np.float32) for n, b in bits.items()})
    curve = []
    for q in range(18, 24):
        b, pq, _ = run(train[: 2 ** q + 1], dev, test, n_omega)
        curve.append(dict(log2_characters=q, e14=float(b["e14"].mean()), soft_context=float(b["soft_context"].mean()),
                          shuffled_context=float(b["shuffled_context"].mean())))
        print(json.dumps(curve[-1]), flush=True)
    res["learning_curve"] = curve
    xs = np.array([c["log2_characters"] for c in curve], float)
    res["power_law"] = {}
    for name in ("e14", "soft_context"):
        ys = np.array([c[name] for c in curve])
        f = least_squares(lambda t: t[0] + t[1] * 2.0 ** (-t[2] * (xs - 18)) - ys, [4.4, 4.0, 0.25], bounds=([0, 0, 0.01], [8, 20, 2]))
        res["power_law"][name] = dict(h=float(f.x[0]), A=float(f.x[1]), gamma=float(f.x[2]), rmse=float(np.sqrt((f.fun ** 2).mean())))
    gain = res["paired"]["soft_context_minus_e14"]["all"]
    g18, g23 = curve[0]["soft_context"] - curve[0]["e14"], curve[-1]["soft_context"] - curve[-1]["e14"]
    res["decision"] = dict(pays=bool(gain["hi"] < 0 and res["paired"]["soft_context_minus_shuffled_context"]["all"]["hi"] < 0),
                           worth_having=bool(gain["hi"] < 0 and gain["mean"] <= -0.02),
                           exponent_rises=bool(g23 <= g18 and res["power_law"]["soft_context"]["gamma"] > res["power_law"]["e14"]["gamma"]))
    res["cpu_seconds"] = round(time.process_time() - c0, 1)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k in ("decision", "power_law", "cpu_seconds")}))


if __name__ == "__main__":
    main()
