"""E23 (references/shape_classes_protocol.md): a class model whose classes are read
off a character's shape (its Kangxi radical), added to the E14 count system.

Writes references/evidence/e23_shape_classes/result.json.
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
from ilm.visual_lm.ptlm_memory import RunMemory  # noqa: E402
from summarize_e4 import boot  # noqa: E402

Z = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e23_shape_classes"
DELTA, SEED = 0.5, 20261130


def class_expert(radical, counts, train, streams):
    """Target probabilities of the class model on each stream's windows."""
    n = len(radical)
    other = np.flatnonzero(radical == 0)
    cls = np.empty(n, np.int64)
    cls[radical > 0] = radical[radical > 0] - 1
    cls[other] = 214 + np.arange(len(other))
    n_cls = 214 + len(other)
    size = np.bincount(cls, minlength=n_cls).astype(np.float64)
    mass = np.bincount(cls, weights=counts.astype(np.float64), minlength=n_cls)
    within = (counts + DELTA) / (mass[cls] + DELTA * size[cls])
    mem = RunMemory.build([cls[train] + 2], n_cls + 2).modified_kn(prune_orders=())
    out = []
    for s in streams:
        W = e14.windows(s)
        out.append(e14.kn_target_probs(mem, cls[W]) * within[W[:, 1:]])
    return out


def fit(feat, extra, par, n_omega):
    a0 = (1 - par["eps"]) * feat["kn"] + par["eps"] / n_omega
    weights = {}
    for k in range(4):
        m = feat["klen"] == k
        comps = [a0[m], feat["cache"][par["rho"]][m]] + ([feat["ind"][m]] if k > 0 else []) + ([extra[m]] if extra is not None else [])
        weights[k] = e14.em(np.stack(comps, 1))
    return weights


def apply(feat, extra, par, weights, n_omega):
    a0 = (1 - par["eps"]) * feat["kn"] + par["eps"] / n_omega
    q = np.zeros_like(a0)
    for k in range(4):
        m = feat["klen"] == k
        comps = [a0[m], feat["cache"][par["rho"]][m]] + ([feat["ind"][m]] if k > 0 else []) + ([extra[m]] if extra is not None else [])
        q[m] = np.stack(comps, 1) @ weights[k]
    return -np.log2(q).reshape(-1)


def main():
    out = EVID / "result.json"
    if out.exists():
        raise SystemExit("Frozen result present")
    c0 = time.process_time()
    train, dev, test = (np.load(Z / f"{k}.npy").astype(np.int64) for k in ("train", "dev", "test"))
    radical, counts = np.load(Z / "radical.npy").astype(np.int64), np.load(Z / "counts.npy").astype(np.int64)
    art = np.load(Z / "test_article.npy")[1:]
    n_omega = len(counts)
    par = json.loads((ROOT / "references/evidence/e14/zh.json").read_text())["systems"]["full"]
    par = dict(eps=par["eps"], rho=par["rho"])
    mem = RunMemory.build([train + 2], n_omega + 2).modified_kn(prune_orders=())
    fd, ft = e14.features(mem, dev), e14.features(mem, test)
    frozen = np.load(ROOT / "references/evidence/e14/zh_targets.npz")["full"].astype(np.float64)
    y = e14.windows(test)[:, 1:].reshape(-1)
    seen = counts[y]
    masks = dict(all=np.ones(len(y), bool), never=seen == 0, seen_1_9=(seen >= 1) & (seen <= 9), under_10=seen < 10,
                 seen_10_99=(seen >= 10) & (seen <= 99), at_least_100=seen >= 100)
    han = np.flatnonzero(radical > 0)
    shuffled = radical.copy()
    shuffled[han] = radical[han][np.random.default_rng(SEED).permutation(len(han))]
    bits = {}
    for name, rad in (("e14_refit", None), ("radical_classes", radical), ("shuffled_classes", shuffled)):
        ed, et = class_expert(rad, counts, train, (dev, test)) if rad is not None else (None, None)
        w = fit(fd, ed, par, n_omega)
        bits[name] = apply(ft, et, par, w, n_omega)
        bits[name + "_weights"] = {str(k): [float(x) for x in v] for k, v in w.items()}
    res = dict(protocol="references/shape_classes_protocol.md", delta=DELTA, eps=par["eps"], rho=par["rho"],
               refit_reproduces_e14_max_abs_bits=float(np.abs(bits["e14_refit"] - frozen[: len(y)]).max()),
               targets={k: int(m.sum()) for k, m in masks.items()}, bits={}, paired={},
               weights={k: bits[k + "_weights"] for k in ("e14_refit", "radical_classes", "shuffled_classes")})
    for name in ("e14_refit", "radical_classes", "shuffled_classes"):
        res["bits"][name] = {k: float(bits[name][m].mean()) for k, m in masks.items()}
    for a, b in (("radical_classes", "e14_refit"), ("shuffled_classes", "e14_refit"), ("radical_classes", "shuffled_classes")):
        res["paired"][f"{a}_minus_{b}"] = {k: boot(bits[a] - bits[b], art[: len(y)], m) for k, m in masks.items()}
    p = res["paired"]
    res["decision"] = dict(
        pays_overall=bool(p["radical_classes_minus_e14_refit"]["all"]["hi"] < 0),
        pays_on_rare=bool(p["radical_classes_minus_e14_refit"]["under_10"]["hi"] < 0),
        beats_shuffled=bool(p["radical_classes_minus_shuffled_classes"]["all"]["hi"] < 0))
    res["decision"]["shape_classes_pay"] = bool(all(res["decision"].values()))
    res["cpu_seconds"] = round(time.process_time() - c0, 1)
    EVID.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EVID / "targets.npz", **{k: bits[k].astype(np.float32) for k in ("e14_refit", "radical_classes", "shuffled_classes")})
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("refit check", res["refit_reproduces_e14_max_abs_bits"], "cpu", res["cpu_seconds"])
    for name in res["bits"]:
        print(name, {k: round(v, 3) for k, v in res["bits"][name].items()})
    for name, d in res["paired"].items():
        print(name, {k: (round(v["mean"], 4), round(v["lo"], 4), round(v["hi"], 4)) for k, v in d.items() if k in ("all", "never", "under_10")})
    print(res["decision"])


if __name__ == "__main__":
    main()
