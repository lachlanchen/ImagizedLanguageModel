"""Compute-quality frontier and the registered CPU-second multipliers
(E14, E15, E11b, E13), from frozen evidence only. Works on whatever results
exist and says which are missing.

For each count-based system (its test bits and its CPU-seconds), find the first
transformer checkpoint whose test bits are at or below it. The multiplier is
the transformer's cumulative training CPU-seconds there, divided by the
system's CPU-seconds. If no checkpoint reaches it, the result is a lower bound
"> total / cost" and nothing larger.
Writes references/evidence/frontier.json and
publication/ilm-theory/figures/fig_frontier.tex.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "references/evidence"
FIG = ROOT / "publication/ilm-theory/figures/fig_frontier.tex"


def read(p):
    p = EV / p
    return json.loads(p.read_text()) if p.exists() else None


def multiplier(curve, level, cost):
    """curve: [(cumulative cpu seconds, bits)] in training order."""
    for cpu, bits in curve:
        if bits <= level:
            return dict(reached=True, transformer_cpu_seconds=cpu, multiplier=cpu / cost, text=f"{cpu / cost:.0f}x")
    if not curve:
        return dict(reached=None, text="transformer run not finished")
    total = curve[-1][0]
    return dict(reached=False, transformer_cpu_seconds=total, multiplier_lower_bound=total / cost, text=f"> {total / cost:.0f}x")


def main():
    out = dict(missing=[])
    # ---------------- Chinese
    e14, long_run = read("e14/zh.json"), read("e11b_zh/T_long.json")
    partial = long_run is None and read("e11b_zh/T_long_partial.json") is not None
    if partial:
        long_run = read("e11b_zh/T_long_partial.json")
        out["missing"].append(f"e11b_zh/T_long.json is partial: {len(long_run['passes'])} of 10 passes")
    zh = dict(systems=[], transformer=[])
    curve = []
    if long_run:
        cum = long_run["cumulative_train_cpu_seconds"]
        curve = [(c, p["all"]) for c, p in zip(cum, long_run["passes"])]
        zh["transformer"] = [dict(passes=p["passes"], cpu_seconds=c, bits=p["all"]) for c, p in zip(cum, long_run["passes"])]
        zh["registered_wall_clock"] = long_run.get("reached", "pending the full ten passes")
    else:
        out["missing"].append("e11b_zh/T_long.json (ten-pass Chinese transformer)")
    if e14:
        cs = e14["cpu_seconds"]
        zh["systems"].append(dict(name="4-gram Kneser-Ney counts", bits=e14["bits"]["kn_alone"]["all"], cpu_seconds=cs["memory_build"]))
        zh["systems"].append(dict(name="counts + cache + induction (E14)", bits=e14["bits"]["full"]["all"], cpu_seconds=cs["total"]))
    for arm, label in (("KT", "E14 + table tilt (E15)"), ("KG", "E14 + pixel tilt (E15)")):
        r = read(f"e15_zh/{arm}.json")
        if not r:
            out["missing"].append(f"e15_zh/{arm}.json")
            continue
        for step, c in r["checkpoints"].items():
            zh["systems"].append(dict(name=f"{label}, {step} updates", bits=c["bits"]["all"],
                                      cpu_seconds=r["base"]["cpu_seconds"] + c["train_cpu_seconds"]))
    for s in zh["systems"]:
        s["against_transformer"] = multiplier(curve, s["bits"], s["cpu_seconds"])
        if partial and not s["against_transformer"].get("reached"):
            s["against_transformer"]["text"] += f" so far ({len(long_run['passes'])} of 10 passes)"
    # E14c: the count memory's learning curve, and the multipliers at the transformer's one-pass quality
    lc, e4 = read("e14/zh_learning_curve.json"), read("e4_zh/T.json")
    if lc and e4:
        zh["count_curve"] = [dict(training_symbols=r["training_symbols"], cpu_seconds=r["build_cpu_seconds"], bits=r["test_bits"]) for r in lc["curve"]]
        one_pass = e4["checkpoints"]["4096"]["all"]
        hit = [r for r in lc["curve"] if r["test_bits"] <= one_pass]
        rev = dict(transformer_one_pass_bits=one_pass, transformer_training_symbols=2 ** 23)
        if hit:
            r = hit[0]
            first = r is lc["curve"][0]
            rev.update(count_memory_training_symbols=r["training_symbols"], count_memory_bits=r["test_bits"],
                       count_memory_cpu_seconds=r["build_cpu_seconds"],
                       data_multiplier=("> " if first else "") + f"{2 ** 23 / r['training_symbols']:.0f}x",
                       wall_clock_note=f"E4 recorded {e4['train_seconds']} s of wall clock on 3 threads for the transformer's pass, evaluations included")
            if long_run:
                per_update = long_run["passes"][0]["train_cpu_seconds"] / (long_run["total_updates"] / len(long_run["passes"]))
                cpu = per_update * 4096
                rev.update(transformer_cpu_seconds_per_update=per_update, transformer_one_pass_cpu_seconds=cpu,
                           compute_multiplier=("> " if first else "") + f"{cpu / r['build_cpu_seconds']:.0f}x")
                zh["transformer_within_pass"] = [dict(updates=int(k), cpu_seconds=per_update * int(k), bits=c["all"])
                                                 for k, c in sorted(e4["checkpoints"].items(), key=lambda kv: int(kv[0]))]
            else:
                rev["compute_multiplier"] = "pending the ten-pass run's CPU-seconds per update"
        zh["at_transformer_one_pass_quality"] = rev
    out["zh"] = zh
    # ---------------- cuneiform
    cu14, cuT = read("e14/cuneiform.json"), read("e13_cuneiform/T.json")
    cu = dict(systems=[], transformer=[])
    curve = []
    if cuT:
        curve = [(c["train_cpu_seconds"], c["all"]) for _, c in sorted(cuT["checkpoints"].items(), key=lambda kv: int(kv[0]))]
        cu["transformer"] = [dict(updates=int(k), cpu_seconds=c["train_cpu_seconds"], bits=c["all"])
                             for k, c in sorted(cuT["checkpoints"].items(), key=lambda kv: int(kv[0]))]
    else:
        out["missing"].append("e13_cuneiform/T.json (cuneiform table transformer)")
    if cu14:
        cs = cu14["cpu_seconds"]
        cu["systems"].append(dict(name="4-gram Kneser-Ney counts", bits=cu14["bits"]["kn_alone"]["all"], cpu_seconds=cs["memory_build"]))
        cu["systems"].append(dict(name="counts + cache + induction (E14)", bits=cu14["bits"]["full"]["all"], cpu_seconds=cs["total"]))
    for s in cu["systems"]:
        s["against_transformer"] = multiplier(curve, s["bits"], s["cpu_seconds"])
    lc = read("e14/cuneiform_learning_curve.json")
    if lc:
        cu["count_curve"] = [dict(training_symbols=r["training_symbols"], cpu_seconds=r["build_cpu_seconds"], bits=r["test_bits"]) for r in lc["curve"]]
        if cuT:
            final = cu["transformer"][-1]
            hit = [r for r in lc["curve"] if r["test_bits"] <= final["bits"]]
            if hit:
                r = hit[0]
                first = r is lc["curve"][0]
                cu["at_transformer_final_quality"] = dict(
                    transformer_bits=final["bits"], transformer_cpu_seconds=final["cpu_seconds"],
                    count_memory_training_symbols=r["training_symbols"], count_memory_bits=r["test_bits"],
                    count_memory_cpu_seconds=r["build_cpu_seconds"],
                    data_multiplier=("> " if first else "") + f"{2 ** 22 / r['training_symbols']:.0f}x",
                    compute_multiplier=("> " if first else "") + f"{final['cpu_seconds'] / r['build_cpu_seconds']:.0f}x")
    out["cuneiform"] = cu
    (EV / "frontier.json").write_text(json.dumps(out, indent=1) + "\n")
    # ---------------- figure
    L = [r"\documentclass[tikz,border=6pt]{standalone}", r"\input{figstyle}", r"\definecolor{tfm}{HTML}{4D4D4D}", r"\begin{document}", r"\begin{tikzpicture}",
         r"\pgfplotsset{every axis/.append style={label style={font=\scriptsize},tick label style={font=\scriptsize},legend style={font=\scriptsize,draw=none,fill=none},axis lines=left}}"]
    for k, (key, title, unit) in enumerate((("zh", "Chinese Wikipedia", "character"), ("cuneiform", "Sumerian cuneiform", "symbol"))):
        d = out[key]
        at = "" if k == 0 else r"at={($(a0.east)+(2.4cm,0)$)},anchor=west,"
        L.append(rf"\begin{{axis}}[name=a{k},{at}width=10.2cm,height=6.4cm,xmode=log,xlabel={{training cost (CPU-seconds)}},"
                 rf"ylabel={{test bits per {unit}}},title={{\small\textbf{{{'ab'[k]}}}\enspace {title}}},legend style={{at={{(0.98,0.98)}},anchor=north east}}]")
        if d["transformer"]:
            pts = " ".join(f"({t['cpu_seconds']},{t['bits']:.4f})" for t in d["transformer"])
            L.append(rf"\addplot[tfm,thick,mark=*,mark size=1.6pt] coordinates {{{pts}}};")
            L.append(r"\addlegendentry{table transformer}")
        if d.get("transformer_within_pass"):
            pts = " ".join(f"({t['cpu_seconds']:.1f},{t['bits']:.4f})" for t in d["transformer_within_pass"])
            L.append(rf"\addplot[tfm,dashed,mark=o,mark size=1.4pt] coordinates {{{pts}}};")
            L.append(r"\addlegendentry{table transformer, within its first pass}")
        if d.get("count_curve"):
            pts = " ".join(f"({t['cpu_seconds']},{t['bits']:.4f})" for t in d["count_curve"])
            L.append(rf"\addplot[cnt,thick,mark=square,mark size=1.8pt] coordinates {{{pts}}};")
            L.append(r"\addlegendentry{count memory on $2^{k}$ training symbols}")
        counts = [s for s in d["systems"] if "tilt" not in s["name"] and "Kneser" not in s["name"]]
        if counts:
            pts = " ".join(f"({s['cpu_seconds']},{s['bits']:.4f})" for s in counts)
            L.append(rf"\addplot[cnt,only marks,mark=square*,mark size=2.4pt] coordinates {{{pts}}};")
            L.append(r"\addlegendentry{counts + cache + induction}")
        for arm, colour, label in (("table tilt", "muted", "count system + table correction"), ("pixel tilt", "vis", "count system + pixel correction")):
            pts = " ".join(f"({s['cpu_seconds']},{s['bits']:.4f})" for s in d["systems"] if arm in s["name"])
            if pts:
                L.append(rf"\addplot[{colour},thick,mark=triangle*,mark size=2.2pt] coordinates {{{pts}}};")
                L.append(rf"\addlegendentry{{{label}}}")
        L.append(r"\end{axis}")
    L += [r"\end{tikzpicture}", r"\end{document}"]
    FIG.write_text("\n".join(L) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
