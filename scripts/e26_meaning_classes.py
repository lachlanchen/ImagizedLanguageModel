"""E26 (references/meaning_image_protocol.md): classes of similar meaning image,
added as a class expert to the E14 count system; and the learning-curve exponent
with and without them.

Writes references/evidence/e26_meaning_classes/result.json.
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
from ilm import meaning_image as mi  # noqa: E402
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e26_meaning_classes"
KM, DELTA, SEED = 512, 0.5, 20261130


def class_map(labels, has, n_omega):
    """Clustered characters share a class; every other character is its own."""
    cls = np.empty(n_omega, np.int64)
    cls[has] = labels
    other = np.flatnonzero(~has)
    cls[other] = KM + np.arange(len(other))
    return cls, KM + len(other)


def expert(cls, n_cls, counts, train, streams):
    size = np.bincount(cls, minlength=n_cls).astype(np.float64)
    mass = np.bincount(cls, weights=counts.astype(np.float64), minlength=n_cls)
    within = (counts + DELTA) / (mass[cls] + DELTA * size[cls])
    mem = RunMemory.build([cls[train] + 2], n_cls + 2).modified_kn(prune_orders=())
    return [e14.kn_target_probs(mem, cls[e14.windows(s)]) * within[e14.windows(s)[:, 1:]] for s in streams]


def run(train, dev, test, n_omega, par=None):
    """Bits of the E14 system and of the system with meaning classes (and shuffled classes)."""
    counts = np.bincount(train, minlength=n_omega)
    mem = RunMemory.build([train + 2], n_omega + 2).modified_kn(prune_orders=())
    fd, ft = e14.features(mem, dev), e14.features(mem, test)
    if par is None:
        best = e14.fit(fd, n_omega)
        par = dict(eps=best["eps"], rho=best["rho"])
    img, has, _, _ = mi.images(train, n_omega)
    k = min(KM, max(2, int(has.sum()) // 4))
    labels = mi.kmeans(img[has], k, seed=SEED)
    out = {}
    for name, lab in (("e14", None), ("meaning_classes", labels), ("shuffled_classes", labels[np.random.default_rng(SEED).permutation(len(labels))])):
        ed = et = None
        if lab is not None:
            cls, n_cls = class_map(lab, has, n_omega)
            ed, et = expert(cls, n_cls, counts, train, (dev, test))
        w = fit(fd, ed, par, n_omega)
        out[name] = apply(ft, et, par, w, n_omega)
    return out, par, int(has.sum()), k, counts


def main():
    out_path = EVID / "result.json"
    if out_path.exists():
        raise SystemExit("Frozen result present")
    c0 = time.process_time()
    train, dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "dev", "test"))
    art = np.load(Z / "test_article.npy")[1:]
    n_omega = len(np.load(Z / "counts.npy"))
    frozen = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    bits, par, n_img, k, counts = run(train, dev, test, n_omega, dict(eps=frozen["eps"], rho=frozen["rho"]))
    y = e14.windows(test)[:, 1:].reshape(-1)
    seen = counts[y]
    masks = dict(all=np.ones(len(y), bool), under_10=seen < 10, seen_10_99=(seen >= 10) & (seen <= 99), seen_100_999=(seen >= 100) & (seen <= 999),
                 at_least_1000=seen >= 1000)
    res = dict(protocol="references/meaning_image_protocol.md", clusters=k, characters_clustered=n_img, eps=par["eps"], rho=par["rho"],
               bits={n: {m: float(b[v].mean()) for m, v in masks.items()} for n, b in bits.items()}, paired={})
    for a, b in (("meaning_classes", "e14"), ("shuffled_classes", "e14"), ("meaning_classes", "shuffled_classes")):
        res["paired"][f"{a}_minus_{b}"] = {m: boot(bits[a] - bits[b], art[: len(y)], v) for m, v in masks.items()}
    p = res["paired"]
    gain = p["meaning_classes_minus_e14"]["all"]
    res["decision"] = dict(pays=bool(gain["hi"] < 0 and p["meaning_classes_minus_shuffled_classes"]["all"]["hi"] < 0),
                           worth_having=bool(gain["hi"] < 0 and gain["mean"] <= -0.02))
    np.savez_compressed(EVID / "targets.npz", **{n: b.astype(np.float32) for n, b in bits.items()})
    # secondary: learning curves from prefixes of the training text
    curve = []
    for q in range(18, 24):
        b, pq, n_img_q, kq, _ = run(train[: 2 ** q + 1], dev, test, n_omega)
        curve.append(dict(log2_characters=q, clusters=kq, characters_clustered=n_img_q, eps=pq["eps"], rho=pq["rho"],
                          e14=float(b["e14"].mean()), meaning_classes=float(b["meaning_classes"].mean()), shuffled_classes=float(b["shuffled_classes"].mean())))
        print(json.dumps(curve[-1]), flush=True)
    res["learning_curve"] = curve
    xs = np.array([c["log2_characters"] for c in curve], float)
    res["power_law"] = {}
    for name in ("e14", "meaning_classes"):
        ys = np.array([c[name] for c in curve])
        f = least_squares(lambda t: t[0] + t[1] * 2.0 ** (-t[2] * (xs - 18)) - ys, [4.4, 4.0, 0.25], bounds=([0, 0, 0.01], [8, 20, 2]))
        res["power_law"][name] = dict(h=float(f.x[0]), A=float(f.x[1]), gamma=float(f.x[2]), rmse=float(np.sqrt((f.fun ** 2).mean())))
    res["cpu_seconds"] = round(time.process_time() - c0, 1)
    EVID.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("learning_curve", "protocol")})[:1800])


if __name__ == "__main__":
    main()
