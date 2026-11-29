"""Registered decisions for E4 (references/ilm_etymology_protocol.md).

Reads the frozen per-arm results and final per-target arrays and writes
references/evidence/e4_zh/summary.json: learning curves, frequency bins,
radical log-loss, paired article-bootstrap differences, data multipliers
and parameter counts.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/zh_glyph"
EVID = ROOT / "references/evidence/e4_zh"
ARMS = ("T", "G", "GT", "E")
BINS = (("0", 0, 1), ("1-9", 1, 10), ("10-99", 10, 100), ("100-999", 100, 1000), (">=1000", 1000, 1 << 62))
CHECK = (128, 256, 512, 1024, 2048, 4096)
BOOT = 2000


def boot(values, groups, mask, reps=BOOT, seed=7):
    v, g = values[mask].astype(np.float64), groups[mask]
    if len(v) == 0:
        return None
    ug, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(ug))
    cnts = np.bincount(inv, minlength=len(ug)).astype(np.float64)
    draws = np.random.default_rng(seed).integers(0, len(ug), size=(reps, len(ug)))
    stats = sums[draws].sum(1) / np.maximum(cnts[draws].sum(1), 1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), n=int(mask.sum()))


def multiplier(curve_T, n_arm, bpc_arm):
    """N_T at which T reaches bpc_arm (log-linear interpolation), divided by n_arm."""
    xs = [math.log2(n) for n, _ in curve_T]
    ys = [b for _, b in curve_T]
    if bpc_arm < min(ys):
        return dict(value=None, text=f"> {curve_T[-1][0] / n_arm:g}")
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 >= bpc_arm >= y1:
            x = x0 + (y0 - bpc_arm) / (y0 - y1) * (x1 - x0) if y0 != y1 else x0
            return dict(value=2 ** x / n_arm, text=f"{2 ** x / n_arm:.2f}")
    return dict(value=curve_T[0][0] / n_arm, text=f"<= {curve_T[0][0] / n_arm:g}")


def main():
    d = {k: np.load(DATA / f"{k}.npy") for k in ("test", "test_article", "counts", "radical")}
    y = d["test"][1:]
    art = d["test_article"][1:]
    cnt = d["counts"][y]
    res = {a: json.loads((EVID / f"{a}.json").read_text()) for a in ARMS if (EVID / f"{a}.json").exists()}
    fin = {a: dict(np.load(EVID / f"{a}_final_targets.npz")) for a in res}
    out = dict(arms=list(res), parameters={}, curves={}, final={}, paired={}, multiplier={})
    for a, r in res.items():
        out["parameters"][a] = dict(total=r["parameters"], lexicon=r["lexicon_parameters"], body=r["body_parameters"])
        out["curves"][a] = [[r["checkpoints"][str(s)]["targets_seen"], r["checkpoints"][str(s)]["all"]] for s in CHECK]
        out["final"][a] = r["checkpoints"]["4096"]
    masks = {"all": np.ones(len(y), bool)}
    for name, lo, hi in BINS:
        masks[name] = (cnt >= lo) & (cnt < hi)
    for a, b in (("G", "T"), ("GT", "T"), ("E", "T"), ("G", "E")):
        if a not in fin or b not in fin:
            continue
        key = f"{a}-{b}"
        out["paired"][key] = {}
        for name, m in masks.items():
            db = fin[a]["bits"] - fin[b]["bits"]
            dr = fin[a]["rbits"] - fin[b]["rbits"]
            mr = m & ~np.isnan(dr)
            out["paired"][key][name] = dict(bpc=boot(db, art, m), radical=boot(dr, art, mr))
    if "T" in res:
        for a in res:
            if a == "T":
                continue
            out["multiplier"][a] = [dict(targets_seen=n, bpc=b, **multiplier(out["curves"]["T"], n, b))
                                    for n, b in out["curves"][a]]
    p = out["paired"]

    def upper(key, bin_, field):
        v = p.get(key, {}).get(bin_, {}).get(field)
        return None if v is None else v["hi"]

    if "G-T" in p:
        out["decisions"] = dict(
            pixel_lexicon_success=all((upper("G-T", b, "bpc") or 1) < 0 for b in ("all", "0", "1-9")),
            etymology_from_pixels=all((upper("G-T", b, "radical") or 1) < 0 for b in ("0", "1-9")),
            abandon_component_transfer=not any((upper("G-T", b, f) or 1) < 0 for b in ("0", "1-9") for f in ("bpc", "radical")),
        )
    (EVID / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(parameters=out["parameters"], curves=out["curves"], decisions=out.get("decisions"),
                          multiplier={a: [m["text"] for m in v] for a, v in out["multiplier"].items()}), indent=1))
    for key, v in p.items():
        for name, s in v.items():
            b, r = s["bpc"], s["radical"]
            print(key, name, "bpc %+.3f [%+.3f, %+.3f] n=%d" % (b["mean"], b["lo"], b["hi"], b["n"]) if b else "-",
                  "| radical %+.3f [%+.3f, %+.3f]" % (r["mean"], r["lo"], r["hi"]) if r else "")


if __name__ == "__main__":
    main()
