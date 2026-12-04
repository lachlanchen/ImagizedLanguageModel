"""Numbers and figures of the Nature-style article, straight from the frozen result
files. Rerun after any result lands; the article picks up the new values.

Writes numbers.tex and figures/fig_{learning,shape,eras,dataset}.tex.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EV = ROOT / "references/evidence"
FIG = HERE / "figures"
BLUE, ORANGE, GREEN, PURPLE, GREY, RED = "ilmblue", "ilmorange", "ilmgreen", "ilmpurple", "ilmgrey", "ilmred"
BINS = ["0", "1-9", "10-99", "100-999", ">=1000"]
BIN_LABEL = ["never", "1--9", "10--99", "100--999", "{$\\geq$1,000}"]


def load(path):
    p = EV / path
    return json.loads(p.read_text()) if p.exists() else None


def coords(pairs):
    return " ".join(f"({x},{y})" for x, y in pairs)


def main():
    FIG.mkdir(exist_ok=True)
    N = {}

    def num(name, value, fmt="{:.3f}"):
        new = fmt.format(value) if not isinstance(value, str) else value
        if name in N and N[name] != new:  # two tests must not share a name: the later would silently replace the earlier in the text
            raise SystemExit(f"number {name} is defined twice: {N[name]} and {new}")
        N[name] = new

    e14, curve, hist = load("e14/zh.json"), load("e14/zh_learning_curve.json")["curve"], load("e14/zh_history.json")
    cun = load("e14/cuneiform.json")
    e4 = load("e4_zh/summary.json")
    tl = load("e11b_zh/T_long.json") or load("e11b_zh/T_long_partial.json")
    e22 = load("e22_learning_curve_law/result.json") or load("e22_learning_curve_law/partial.json")
    e17, e19, e20, e21 = load("e17_cross_era/result.json"), load("e19_contextual_reading/result.json"), load("e20_sound_in_shape/result.json"), load("e21_chronology/result.json")
    e24, e25, e26 = load("e24_type_consistent_reading/result.json"), load("e25_meaning_in_shape/result.json"), load("e26_meaning_classes/result.json")
    e27, e28, e29 = load("e27_soft_decipherment/result.json"), load("e28_soft_context/result.json"), load("e29_corpus_induction/result.json")
    e30, e31, e32 = load("e30_font_independent_layer/result.json"), load("e31_suffix_memory/result.json"), load("e32_emotion_image/result.json")
    man = json.loads((ROOT / "datasets/ilm_etym/MANIFEST.json").read_text())
    gstats = json.loads((ROOT / "datasets/ilm_etym/glyphs/stats.json").read_text())

    # ---------------- learning by counting
    num("CountSystemBits", e14["bits"]["full"]["all"])
    num("KNBits", e14["bits"]["kn_alone"]["all"])
    num("CountSystemCPU", e14["cpu_seconds"]["total"], "{:.0f}")
    num("CountSystemUnseen", e14["bits"]["full"]["0"], "{:.1f}")
    num("KNUnseen", e14["bits"]["kn_alone"]["0"], "{:.1f}")
    num("HistoryBits", hist["lengths"]["1024"]["test_bits"]["all"])
    num("CuneiformBits", cun["bits"]["full"]["all"])
    num("CuneiformKN", cun["bits"]["kn_alone"]["all"])
    count_pts = [(r["log2_training_symbols"], r["test_bits"]) for r in curve]
    count_cpu = [(r["build_cpu_seconds"], r["test_bits"]) for r in curve]
    ext_pts, ext_cpu = [], []
    if e22:
        for p in ("24", "25", "26", "27"):
            if p in e22["sizes"]:
                r = e22["sizes"][p]
                ext_pts.append((int(p), r["bits"]))
                ext_cpu.append((r["build_cpu_seconds"], r["bits"]))
                num(f"LawMeasured{'ABCD'[int(p) - 24]}", r["bits"])
                num(f"LawError{'ABCD'[int(p) - 24]}", r["error"], "{:+.3f}")
        num("LawLargest", f"2$^{{{max(int(p) for p in e22['sizes'])}}}$")
        num("LawDecision", e22.get("decision", "pending"))
        last = e22["sizes"][str(max(int(p) for p in e22["sizes"]))]
        num("LawLargestBits", last["bits"])
        num("LawLargestCPU", last["build_cpu_seconds"], "{:.0f}")
        num("LawLargestGB", last["table_bytes"] / 2 ** 30, "{:.1f}")
        if e22.get("refit"):
            num("RefitH", e22["refit"]["h"], "{:.2f}")
            num("RefitGamma", e22["refit"]["gamma"], "{:.3f}")
            num("RefitHalving", 2 ** (1 / e22["refit"]["gamma"]), "{:.0f}")
        if e22.get("full_system_at_largest"):
            num("LawFullSystem", e22["full_system_at_largest"]["bits"])
    h, A, g = 4.447, 3.953, 0.254
    num("FitH", h, "{:.2f}")
    num("FitGamma", g, "{:.3f}")
    num("FitHalving", 2 ** (1 / g), "{:.0f}")
    law = [(x, h + A * 2 ** (-g * (x - 18))) for x in np.linspace(18, 27.4, 60)]
    t_one = [(np.log2(a), b) for a, b in e4["curves"]["T"]]
    passes = tl["passes"]
    cum, t_cpu = 0.0, []
    for p in passes:
        cum += p["train_cpu_seconds"]
        t_cpu.append((cum, p["all"], p["passes"]))
    num("TPasses", len(passes), "{:d}")
    num("TLastBits", passes[-1]["all"])
    num("TLastCPU", t_cpu[-1][0], "{:,.0f}")
    num("TLastHours", t_cpu[-1][0] / 3600, "{:.0f}")
    num("TFirstBits", passes[0]["all"])
    num("TFirstCPU", t_cpu[0][0], "{:,.0f}")
    # compute multiplier at the quality the transformer has reached: smallest count memory at or below it
    allc = sorted([(r["test_bits"], r["build_cpu_seconds"], r["log2_training_symbols"]) for r in curve] +
                  [(b, c, p) for (c, b), (p, _) in zip(ext_cpu, ext_pts)], key=lambda r: -r[0])
    match = next((r for r in allc if r[0] <= passes[-1]["all"]), None)
    if match:
        num("MatchBits", match[0])
        num("MatchCPU", match[1], "{:.1f}")
        num("MatchChars", f"2$^{{{match[2]}}}$")
        num("ComputeMultiplier", t_cpu[-1][0] / match[1], "{:,.0f}")
        num("DataMultiplier", (2 ** 23) / (2 ** match[2]), "{:.0f}")
    best_T = min(p["all"] for p in passes)
    num("TBestBits", best_T)
    for arm in ("T", "G", "GT", "E"):
        num(f"Arm{arm}", e4["final"][arm]["all"])
        num(f"Arm{arm}Unseen", e4["final"][arm]["0"]["bpc"], "{:.1f}")
    (FIG / "fig_learning.tex").write_text(r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=3 by 1, horizontal sep=14mm}, height=50mm, tick label style={font=\sffamily\scriptsize},
  label style={font=\sffamily\scriptsize}, title style={font=\sffamily\small\bfseries, at={(-0.24,1.0)}, anchor=south west},
  legend style={font=\sffamily\tiny, draw=none, fill=none, row sep=-2pt}, axis lines=left, tick align=outside, enlargelimits=0.04]
\nextgroupplot[width=62mm, title={a}, xlabel={training characters}, ylabel={bits per character}, xmin=18, xmax=27.5, ymin=5, ymax=11.8,
  xtick={18,20,22,24,26}, xticklabels={$2^{18}$,$2^{20}$,$2^{22}$,$2^{24}$,$2^{26}$}, ytick={6,8,10}, legend cell align=left, legend style={at={(1.0,1.0)}, anchor=north east, font=\sffamily\tiny, draw=none, fill=none, row sep=-2pt}]
\addplot[%(orange)s, mark=square*, mark size=1.4pt, thick] coordinates {%(t_one)s};
\addlegendentry{transformer, one pass}
\addplot[%(blue)s, mark=*, mark size=1.4pt, thick] coordinates {%(count)s};
\addlegendentry{count memory}
\addplot[%(blue)s, only marks, mark=o, mark size=1.9pt, thick] coordinates {%(ext)s};
\addlegendentry{count memory, new sizes}
\addplot[%(grey)s, dashed, thick] coordinates {%(law)s};
\addlegendentry{power law fixed in advance}
\nextgroupplot[width=62mm, title={b}, xmode=log, xlabel={training CPU-seconds}, ylabel={bits per character}, ymin=5, ymax=9.9, xmin=0.15, xmax=120000,
  ytick={5,6,7,8,9}, legend cell align=left, legend style={at={(1.0,1.0)}, anchor=north east, font=\sffamily\tiny, draw=none, fill=none, row sep=-2pt}]
\addplot[%(blue)s, mark=*, mark size=1.4pt, thick] coordinates {%(count_cpu)s};
\addlegendentry{count memory}
\addplot[%(blue)s, only marks, mark=o, mark size=1.9pt, thick] coordinates {%(ext_cpu)s};
\addlegendentry{count memory, new sizes}
\addplot[%(green)s, only marks, mark=diamond*, mark size=2.4pt] coordinates {(%(sys_cpu)s,%(sys_bits)s)};
\addlegendentry{count system}
\addplot[%(orange)s, mark=square*, mark size=1.4pt, thick] coordinates {%(t_cpu)s};
\addlegendentry{transformer, by pass}
\nextgroupplot[width=46mm, title={c}, ybar, bar width=7pt, ymin=0, ymax=38, ylabel={bits per never-seen character}, symbolic x coords={T,KN,G,CS},
  xtick=data, xticklabels={table,counts,pixels,count system}, x tick label style={font=\sffamily\tiny, rotate=25, anchor=east}, enlarge x limits=0.2,
  nodes near coords={\pgfmathprintnumber[fixed, fixed zerofill, precision=1, assume math mode=true]{\pgfplotspointmeta}}, nodes near coords style={font=\sffamily\tiny}]
\addplot[fill=%(blue)s!55, draw=%(blue)s] coordinates {(T,%(uT)s) (KN,%(uKN)s) (G,%(uG)s) (CS,%(uCS)s)};
\draw[%(grey)s, dashed, thick] ({rel axis cs:0,0}|-{axis cs:T,%(uniform)s}) -- ({rel axis cs:1,0}|-{axis cs:T,%(uniform)s});
\node[font=\sffamily\tiny, anchor=south east, inner sep=1pt] (u) at ({rel axis cs:1,0}|-{axis cs:T,20.5}) {uniform guess};
\coordinate (uline) at ({rel axis cs:1,0}|-{axis cs:T,%(uniform)s});
\draw[%(grey)s, thin] ([xshift=-2pt]u.south east) -- ([xshift=-2pt]uline);
\end{groupplot}
\end{tikzpicture}
""" % dict(orange=ORANGE, blue=BLUE, grey=GREY, green=GREEN, t_one=coords([(round(a, 2), round(b, 3)) for a, b in t_one]),
           count=coords([(a, round(b, 3)) for a, b in count_pts]), ext=coords([(a, round(b, 3)) for a, b in ext_pts]) or "(18,-1)",
           law=coords([(round(a, 2), round(b, 3)) for a, b in law]), count_cpu=coords([(a, round(b, 3)) for a, b in count_cpu]),
           ext_cpu=coords([(a, round(b, 3)) for a, b in ext_cpu]) or "(1,-1)", sys_cpu=N["CountSystemCPU"], sys_bits=N["CountSystemBits"],
           t_cpu=coords([(round(a), round(b, 3)) for a, b, _ in t_cpu]), uT=N["ArmTUnseen"], uKN=N["KNUnseen"], uG=N["ArmGUnseen"], uCS=N["CountSystemUnseen"],
           uniform="%.2f" % np.log2(e4["vocabulary"] if "vocabulary" in e4 else 22298)))

    # ---------------- what a shape adds
    bars = "\n".join(
        r"\addplot[fill=%s!60, draw=%s] coordinates {%s};" % (col, col, coords([(i, round(e4["final"][arm][b]["bpc"], 2)) for i, b in enumerate(BINS)]))
        + "\n\\addlegendentry{%s}" % lab
        for arm, col, lab in (("T", BLUE, "table"), ("G", GREEN, "pixels"), ("GT", ORANGE, "pixels + table"), ("E", PURPLE, "component codes")))
    stage_names = [("old_chinese", "Old Chinese"), ("middle_chinese", "Middle Chinese"), ("cantonese", "Cantonese"), ("mandarin", "Mandarin")]
    for key, _ in stage_names:
        tag = "".join(w.capitalize() for w in key.split("_"))
        num(f"Sound{tag}Bits", e20["own"][key]["syllable"]["bits"], "{:.2f}")
        num(f"Sound{tag}Share", 100 * e20["own"][key]["syllable"]["share_removed"], "{:.0f}")
        num(f"Sound{tag}RimeShare", 100 * e20["common"][key]["rime"]["share_removed"], "{:.0f}")
        num(f"Sound{tag}RimeBits", e20["common"][key]["rime"]["bits"], "{:.2f}")
    num("SoundMandarinLo", e20["own"]["mandarin"]["syllable"]["bits_interval"][0], "{:.2f}")
    num("SoundMandarinHi", e20["own"]["mandarin"]["syllable"]["bits_interval"][1], "{:.2f}")
    num("SoundMandarinRef", e20["own"]["mandarin"]["syllable"]["reference_bits"], "{:.1f}")
    num("SoundChars", e20["own"]["mandarin"]["syllable"]["characters"], "{:,d}")
    num("SoundSeries", e20["own"]["mandarin"]["syllable"]["series"], "{:,d}")
    num("SoundCommon", e20["common_characters"], "{:,d}")
    num("SoundOldMinusMandarin", 100 * e20["old_minus_mandarin_rime_share"]["mean"], "{:+.0f}")
    sound = coords([(i, round(e20["common"][k]["rime"]["bits"], 2)) for i, (k, _) in enumerate(stage_names)])
    share = coords([(i, round(100 * e20["common"][k]["rime"]["share_removed"], 1)) for i, (k, _) in enumerate(stage_names)])
    (FIG / "fig_shape.tex").write_text(r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=3 by 1, horizontal sep=15mm}, height=50mm, tick label style={font=\sffamily\scriptsize},
  label style={font=\sffamily\scriptsize}, title style={font=\sffamily\scriptsize\bfseries, at={(0,1.02)}, anchor=south west},
  legend style={font=\sffamily\tiny, draw=none, fill=none}, axis lines=left, tick align=outside]
\nextgroupplot[width=84mm, title={a}, ybar=0.6pt, bar width=5.2pt, ymin=0, ymax=37, ylabel={bits per character}, xlabel={times the target was seen in training},
  xtick={0,1,2,3,4}, xticklabels={%(binlabels)s}, enlarge x limits=0.14, legend pos=north east, legend columns=2]
%(bars)s
\nextgroupplot[width=46mm, title={b}, ybar, bar width=9pt, ymin=0, ymax=5, ylabel={bits of the rime given by the phonetic part}, xtick={0,1,2,3},
  xticklabels={Old Chinese,Middle Chinese,Cantonese,Mandarin}, x tick label style={font=\sffamily\tiny, rotate=25, anchor=east}, enlarge x limits=0.2,
  nodes near coords, nodes near coords style={font=\sffamily\tiny}]
\addplot[fill=%(purple)s!55, draw=%(purple)s] coordinates {%(sound)s};
\nextgroupplot[width=46mm, title={c}, ybar, bar width=9pt, ymin=0, ymax=80, ylabel={share of rime uncertainty removed (\%%)}, xtick={0,1,2,3},
  xticklabels={Old Chinese,Middle Chinese,Cantonese,Mandarin}, x tick label style={font=\sffamily\tiny, rotate=25, anchor=east}, enlarge x limits=0.2,
  nodes near coords, nodes near coords style={font=\sffamily\tiny}]
\addplot[fill=%(purple)s!25, draw=%(purple)s] coordinates {%(share)s};
\end{groupplot}
\end{tikzpicture}
""" % dict(binlabels=",".join(BIN_LABEL), bars=bars, purple=PURPLE, sound=sound, share=share))

    # ---------------- one sign across eras
    eras = ["oracle bone", "bronze", "Spring and Autumn", "Warring States", "seal", "clerical"]
    short = ["oracle", "bronze", "Spr.\\ \\& Aut.", "Warring St.", "seal", "clerical"]
    raw = coords([(i, round(100 * e17["held_out"][e]["raw_pixels"]["top1"]["mean"], 2)) for i, e in enumerate(eras)])
    lea = coords([(i, round(100 * e17["held_out"][e]["learned"]["top1"]["mean"], 2)) for i, e in enumerate(eras)])
    top10 = coords([(i, round(100 * e17["held_out"][e]["learned"]["top10"], 1)) for i, e in enumerate(eras)])
    for e, tag in (("seal", "Seal"), ("clerical", "Clerical"), ("oracle bone", "Oracle")):
        num(f"Era{tag}Learned", 100 * e17["held_out"][e]["learned"]["top1"]["mean"], "{:.1f}")
        num(f"Era{tag}Raw", 100 * e17["held_out"][e]["raw_pixels"]["top1"]["mean"], "{:.1f}")
        num(f"Era{tag}Ten", 100 * e17["held_out"][e]["learned"]["top10"], "{:.0f}")
    num("EraSealBitsAbove", e17["reading"]["seal"]["learned"]["minus_modern"]["mean"], "{:.2f}")
    S = np.array(e21["measures"]["blurred_pixels"]["similarity"])
    cells = "\n".join(f"{j} {6 - i} {(S[i, j] if i != j else 0.59):.3f}" + ("\n" if j == 6 else "") for i in range(7) for j in range(7))
    shade = lambda v: int(round(8 + 88 * min(1.0, max(0.0, (v - 0.59) / (0.77 - 0.59)))))  # noqa: E731
    labels = "\n".join(r"\fill[ilmblue!%d!white] (axis cs:%.1f,%.1f) rectangle (axis cs:%.1f,%.1f);" % (shade(S[i, j]), j - 0.48, 6 - i - 0.48, j + 0.48, 6 - i + 0.48)
                       + "\n" + r"\node[font=\sffamily\tiny, text=%s] at (axis cs:%d,%d) {%.2f};" % ("white" if shade(S[i, j]) > 55 else "black", j, 6 - i, S[i, j])
                       for i in range(7) for j in range(7) if i != j)
    six, seven = e21["measures"]["blurred_pixels"]["six_historical_stages"], e21["measures"]["blurred_pixels"]["seven_stages"]
    num("ChronoChars", e21["characters"], "{:d}")
    num("ChronoImages", e21["images"], "{:,d}")
    num("ChronoSixSupport", 100 * six["bootstrap_reference_is_unique_best"], "{:.0f}")
    num("ChronoSevenRank", seven["rank_ties_against"], "{:d}")
    num("ChronoSevenOrders", seven["orders"], "{:,d}")
    num("ChronoDecision", e21["decision"])
    read_plot = ""
    if e19:
        names = [("shape_alone", "shape alone", GREY), ("context_alone", "context alone", BLUE), ("shape_and_context", "shape and context", GREEN),
                 ("shape_and_context_true_history", "both, true earlier text", ORANGE)]
        read_plot = "\n".join(
            r"\addplot[fill=%s!60, draw=%s] coordinates {%s};" % (col, col, coords([(i, round(100 * e19["pages"][pg][k]["accuracy"], 1)) for i, pg in enumerate(("seal", "clerical"))]))
            + "\n\\addlegendentry{%s}" % lab for k, lab, col in names)
        if e27:
            read_plot += "\n" + r"\addplot[fill=%s!70, draw=%s] coordinates {%s};" % (PURPLE, PURPLE, coords(
                [(i, round(100 * e27["pages"][pg]["accuracy"], 1)) for i, pg in enumerate(("seal", "clerical"))])) + "\n\\addlegendentry{decipherment by EM}"
        for pg, tag in (("seal", "Seal"), ("clerical", "Clerical")):
            P = e19["pages"][pg]
            num(f"Read{tag}Shape", 100 * P["shape_alone"]["accuracy"], "{:.1f}")
            num(f"Read{tag}Context", 100 * P["context_alone"]["accuracy"], "{:.1f}")
            num(f"Read{tag}Both", 100 * P["shape_and_context"]["accuracy"], "{:.1f}")
            num(f"Read{tag}True", 100 * P["shape_and_context_true_history"]["accuracy"], "{:.1f}")
            num(f"Read{tag}Above", P["shape_and_context"]["minus_modern"]["mean"], "{:.2f}")
            num(f"Read{tag}AboveLo", P["shape_and_context"]["minus_modern"]["lo"], "{:.2f}")
            num(f"Read{tag}AboveHi", P["shape_and_context"]["minus_modern"]["hi"], "{:.2f}")
            num(f"Read{tag}ShapeAbove", P["shape_alone"]["minus_modern"]["mean"], "{:.2f}")
            num(f"Read{tag}Beta", P["beta"], "{:g}")
            d = P["shape_and_context_minus_shape_alone"]
            num(f"Read{tag}GainLo", 100 * d["lo"], "{:.1f}")
            num(f"Read{tag}GainHi", 100 * d["hi"], "{:.1f}")
        num("ReadDecisionContext", "yes" if e19["decisions"]["context_reads_what_shape_cannot"] else "no")
        num("ReadDecisionSeal", "yes" if e19["decisions"]["modern_memory_reads_seal_page"] else "no")
    (FIG / "fig_eras.tex").write_text(r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=3 by 1, horizontal sep=15mm}, height=52mm, tick label style={font=\sffamily\scriptsize},
  label style={font=\sffamily\scriptsize}, title style={font=\sffamily\small\bfseries, at={(-0.24,1.0)}, anchor=south west},
  legend style={font=\sffamily\tiny, draw=none, fill=none}, legend cell align=left, tick align=outside]
\nextgroupplot[width=58mm, title={a}, axis lines=left, ybar=0.6pt, area legend, bar width=5pt, ymin=0, ymax=40, ylabel={held-out characters matched (\%%)}, xtick={0,1,2,3,4,5},
  xticklabels={%(short)s}, x tick label style={font=\sffamily\tiny, rotate=30, anchor=east}, enlarge x limits=0.12, legend pos=north west]
\addplot[fill=%(grey)s!50, draw=%(grey)s] coordinates {%(raw)s};
\addlegendentry{raw pixels, top 1}
\addplot[fill=%(green)s!60, draw=%(green)s] coordinates {%(lea)s};
\addlegendentry{learned, top 1}
\addplot[fill=%(green)s!20, draw=%(green)s] coordinates {%(top10)s};
\addlegendentry{learned, top 10}
\nextgroupplot[width=58mm, height=58mm, title={b}, view={0}{90}, colormap={ilm}{rgb255=(247,251,255) rgb255=(107,174,214) rgb255=(8,48,107)}, point meta min=0.59,
  point meta max=0.78, xtick={0,...,6}, ytick={0,...,6}, xticklabels={O,B,SA,WS,S,C,M}, yticklabels={M,C,S,WS,SA,B,O}, enlargelimits=false, xmin=-0.5, xmax=6.5, ymin=-0.5, ymax=6.5,
  axis on top, xlabel={stage of the script}, xlabel style={font=\sffamily\scriptsize}]
\addplot[draw=none, forget plot] coordinates {(0,0) (6,6)};
%(labels)s
\nextgroupplot[width=60mm, title={c}, axis lines=left, ybar=0.6pt, area legend, bar width=6pt, ymin=0, ymax=%(readmax)s, ylabel={re-rendered characters read (\%%)}, xtick={0,1}, ytick={0,20,40,60},
  xticklabels={seal page,clerical page}, enlarge x limits=0.5, legend columns=2, legend style={at={(0.04,1.0)}, anchor=north west, font=\sffamily\tiny, draw=none, fill=none, /tikz/every even column/.append style={column sep=1.5mm}}]
%(read)s
\end{groupplot}
\end{tikzpicture}
""" % dict(short=",".join(short), grey=GREY, green=GREEN, raw=raw, lea=lea, top10=top10, cells=cells, labels=labels,
           read=read_plot or r"\addplot[draw=none] coordinates {(0,0) (1,0)};", readmax="92" if e19 else "10"))

    # ---------------- the dataset
    per = gstats["evobc"]["per_stage"]
    order = [("oracle", "oracle bone"), ("bronze", "bronze"), ("spring_autumn", "Spr.\\ \\& Aut."), ("warring_states", "Warring St."), ("seal", "seal"), ("clerical", "clerical")]
    ev = coords([(i, per[k]["images"] / 1000) for i, (k, _) in enumerate(order)])
    ob = coords([(0, gstats["obimd"]["glyph_images"] / 1000)])
    ch = coords([(i, per[k]["characters"] / 1000) for i, (k, _) in enumerate(order)])
    num("DataImages", gstats["evobc"]["images"] + gstats["obimd"]["glyph_images"], "{:,d}")
    num("DataEvobc", gstats["evobc"]["images"], "{:,d}")
    num("DataObimd", gstats["obimd"]["glyph_images"], "{:,d}")
    num("DataPieces", gstats["obimd"]["pieces"], "{:,d}")
    num("DataCharsWithImages", man["characters_with_historical_images"], "{:,d}")
    num("DataSixStages", man["characters_by_number_of_stages"].get("6", 0), "{:d}")
    num("DataMB", man["total_bytes"] / 2 ** 20, "{:.0f}")
    zh = json.loads((ROOT / "datasets/ilm_etym/zh/stats.json").read_text())
    en = json.loads((ROOT / "datasets/ilm_etym/en/stats.json").read_text())
    sc = json.loads((ROOT / "datasets/ilm_etym/scripts_stats.json").read_text())
    num("DataChars", zh["characters"], "{:,d}")
    num("DataShuowen", zh["shuowen_entries"], "{:,d}")
    num("DataFormation", zh["with_formation"], "{:,d}")
    num("DataPhonoSemantic", zh["formation_types"]["phono-semantic compound"], "{:,d}")
    num("DataPhoneticAgree", 100 * zh["source_agreement"]["phonetic_agree"] / (zh["source_agreement"]["phonetic_agree"] + zh["source_agreement"]["phonetic_differ"]), "{:.0f}")
    num("DataEnglish", en["word_records"], "{:,d}")
    num("DataEnglishMorph", en["with_morphemes"], "{:,d}")
    num("DataEnglishAncestry", en["with_ancestry"], "{:,d}")
    num("DataEgyptian", sc["egyptian"]["sentences"], "{:,d}")
    num("DataEgyptianEntropy", sc["egyptian"]["unigram_entropy_bits"], "{:.2f}")
    num("DataTablets", sc["sumerian"]["tablets"], "{:,d}")
    num("DataCuneiformEntropy", sc["sumerian"]["unigram_entropy_bits"], "{:.2f}")
    (FIG / "fig_dataset.tex").write_text(r"""\begin{tikzpicture}
\begin{axis}[width=62mm, height=44mm, ybar stacked, bar width=8pt, ymin=0, ylabel={images (thousands)}, xtick={0,...,5}, xticklabels={%(labels)s},
  x tick label style={font=\sffamily\tiny, rotate=30, anchor=east}, tick label style={font=\sffamily\scriptsize}, label style={font=\sffamily\scriptsize},
  axis lines=left, tick align=outside, enlarge x limits=0.12, legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.98,0.98)}, anchor=north east}]
\addplot[fill=%(blue)s!60, draw=%(blue)s] coordinates {%(ev)s};
\addlegendentry{catalogue forms (EVOBC)}
\addplot[fill=%(orange)s!60, draw=%(orange)s] coordinates {%(ob)s (1,0) (2,0) (3,0) (4,0) (5,0)};
\addlegendentry{signs in inscriptions (OBIMD)}
\end{axis}
\end{tikzpicture}
""" % dict(labels=",".join(l for _, l in order), blue=BLUE, orange=ORANGE, ev=ev, ob=ob))
    if e24:
        num("HardSeal", 100 * e24["pages"]["seal"]["rounds"][-1]["accuracy"], "{:.1f}")
        num("HardClerical", 100 * e24["pages"]["clerical"]["rounds"][-1]["accuracy"], "{:.1f}")
    if e25:
        num("MeaningChars", e25["characters_with_image"], "{:,d}")
        num("MeaningVote", 100 * e25["semantic"]["neighbour_vote_accuracy"], "{:.1f}")
        num("MeaningMajority", 100 * e25["semantic"]["majority_label_share"], "{:.1f}")
        num("MeaningShuffled", 100 * e25["semantic_shuffled_images"]["neighbour_vote_accuracy"], "{:.1f}")
        num("MeaningBits", e25["semantic"]["bits"], "{:.2f}")
    if e26:
        g = e26["paired"]["meaning_classes_minus_e14"]["all"]
        num("ClassGain", -g["mean"], "{:.3f}")
        num("ClassGainSmall", e26["learning_curve"][0]["e14"] - e26["learning_curve"][0]["meaning_classes"], "{:.3f}")
    if e27:
        for pg, tag in (("seal", "Seal"), ("clerical", "Clerical")):
            Q = e27["pages"][pg]
            num(f"Decipher{tag}", 100 * Q["accuracy"], "{:.1f}")
            num(f"Decipher{tag}Ceiling", 100 * Q["ceiling"], "{:.0f}")
            num(f"Decipher{tag}Above", Q["minus_modern"]["mean"], "{:.2f}")
            num(f"Decipher{tag}GainLo", 100 * Q["minus_e19"]["lo"], "{:.1f}")
            num(f"Decipher{tag}GainHi", 100 * Q["minus_e19"]["hi"], "{:.1f}")
        num("DecipherDecision", "yes" if e27["decisions"]["soft_pooling_helps"] else "no")
        num("DecipherSealBar", "yes" if e27["decisions"]["modern_memory_reads_seal_page"] else "no")
    if e28:
        g = e28["paired"]["soft_context_minus_e14"]["all"]
        num("SoftGain", -g["mean"], "{:.3f}")
        num("SoftExponent", "yes" if e28["decision"]["exponent_rises"] else "no")
    if e29:
        num("CorpusBits", e29["bits"]["corpus_induction"])
        num("CorpusGain", -e29["paired"]["mean"], "{:.3f}")
        num("CorpusGainLo", -e29["paired"]["hi"], "{:.3f}")
        num("CorpusGainHi", -e29["paired"]["lo"], "{:.3f}")
        num("CorpusGainSmall", -e29["gain_by_size"]["18"], "{:.3f}")
        num("CorpusGammaBase", e29["power_law"]["e14"]["gamma"], "{:.3f}")
        num("CorpusGamma", e29["power_law"]["corpus_induction"]["gamma"], "{:.3f}")
        num("CorpusExponent", "yes" if e29["decision"]["exponent_rises"] else "no")
        num("CorpusMatched", 100 * (1 - e29["by_corpus_match"]["none"]["share"]), "{:.0f}")
    e34 = load("e34_page_image/result.json")
    if e34:
        S = e34["sizes"]
        top = S["23"]
        num("PageBits", top["real"]["bits"])
        num("PageGain", top["real"]["gain"], "{:.3f}")
        num("PageGainLo", -top["real"]["paired"]["hi"], "{:.3f}")
        num("PageGainHi", -top["real"]["paired"]["lo"], "{:.3f}")
        num("PageGainSmall", S["19"]["real"]["gain"], "{:.3f}")
        num("PageGainMid", S["21"]["real"]["gain"], "{:.3f}")
        num("PageShuffled", -top["shuffled"]["gain"], "{:.3f}")
        num("PageMixture", top["mixture_form"]["gain"], "{:.3f}")
        num("PageNew", top["real"]["gain_target_new_in_window"], "{:.3f}")
        num("PageNewShare", 100 * top["real"]["share_new"], "{:.0f}")
        num("PageCountCPU", top["topic_count_cpu_seconds"], "{:.0f}")
        num("PageDecision", "yes" if all(e34["decision"].values()) else "partly")
    e38 = load("e38_meaning_composition/result.json")
    if e38:
        c = e38["compositions"]
        num("ComposeWords", e38["words"], "{:,d}")
        num("ComposeSum", 100 * c["sum"]["first"], "{:.1f}")
        num("ComposeSingle", 100 * c[e38["sum_minus_better_single"]["single"]]["first"], "{:.1f}")
        num("ComposeProduct", 100 * c["product"]["first"], "{:.1f}")
        num("ComposeChance", 100 * e38["chance"], "{:.2f}")
        num("ComposeSumTen", 100 * c["sum"]["first_ten"], "{:.0f}")
        num("ComposeGainLo", 100 * e38["sum_minus_better_single"]["lo"], "{:.1f}")
        num("ComposeGainHi", 100 * e38["sum_minus_better_single"]["hi"], "{:.1f}")
    e15 = load("e15_zh/summary.json")
    if e15:
        num("TiltTable", e15["bits"]["KT"], "{:.4f}")
        num("TiltPixel", e15["bits"]["KG"], "{:.4f}")
        num("TiltBase", e15["bits"]["e14"], "{:.4f}")
        g = e15["paired"]["KG_minus_E14"]["all"]
        num("TiltPixelGain", -g["mean"], "{:.4f}")
        num("TiltPixelGainLo", -g["hi"], "{:.4f}")
        num("TiltPixelGainHi", -g["lo"], "{:.4f}")
        num("TiltUnseen", -e15["paired"]["KG_minus_KT"]["0"]["mean"], "{:.1f}")
        num("TiltRare", -e15["paired"]["KG_minus_KT"]["1-9"]["mean"], "{:.1f}")
        num("TiltCPU", e15["cpu_seconds"]["KG"], "{:,.0f}")
    if e31:
        S = e31["sizes"]
        num("SuffixBits", S["26"]["suffix_memory"])
        num("SuffixBase", S["26"]["e14"])
        for q, tag in (("23", "A"), ("24", "B"), ("25", "C"), ("26", "D")):
            num(f"SuffixGain{tag}", S[q]["gain"], "{:.3f}")
        num("SuffixGainLo", -S["26"]["paired"]["hi"], "{:.3f}")
        num("SuffixGainHi", -S["26"]["paired"]["lo"], "{:.3f}")
        num("SuffixMatchedSmall", 100 * S["23"]["matched_share"], "{:.0f}")
        num("SuffixMatched", 100 * S["26"]["matched_share"], "{:.0f}")
        num("SuffixLongBits", S["26"]["by_match"]["24"]["suffix_memory"], "{:.1f}")
        num("SuffixLongBase", S["26"]["by_match"]["24"]["e14"], "{:.1f}")
        num("SuffixCPU", S["26"]["suffix_array_build_cpu_seconds"] + S["26"]["count_memory_cpu_seconds"] + S["26"]["query_cpu_seconds"], "{:.0f}")
        num("SuffixDecision", "yes" if e31["decision"]["lead_holds_at_scale"] else "no")
    if e32:
        num("ValenceAUC", e32["valence"]["auc"], "{:.2f}")
        num("ValenceLo", e32["valence"]["lo"], "{:.2f}")
        num("ValenceHi", e32["valence"]["hi"], "{:.2f}")
        num("ValenceShuffled", e32["shuffled_images"]["auc"], "{:.2f}")
        num("ValenceHeld", e32["valence"]["good_held_out"] + e32["valence"]["bad_held_out"], "{:d}")
        num("ValenceSeeds", e32["valence"]["good_seeds"] + e32["valence"]["bad_seeds"], "{:d}")
    if e30:
        F = e30["faces"]
        for name, tag in (("Noto Serif Regular", "Serif"), ("ZCOOL QingKe HuangYou", "Display"), ("Zhi Mang Xing", "CursiveA"), ("Liu Jian Mao Cao", "CursiveB")):
            R = F[name]
            num(f"Font{tag}Tokens", 100 * R["layer"]["tokens_recognised"], "{:.1f}")
            num(f"Font{tag}Raw", 100 * R["raw_pixels"]["tokens_recognised"], "{:.1f}")
            num(f"Font{tag}Above", R["layer"]["minus_canonical"]["mean"], "{:.2f}")
            num(f"Font{tag}RawAbove", R["raw_pixels"]["minus_canonical"]["mean"], "{:.2f}")
            if "layer_with_context" in R:
                num(f"Font{tag}ContextAbove", R["layer_with_context"]["minus_canonical"]["mean"], "{:.2f}")
                num(f"Font{tag}ContextTokens", 100 * R["layer_with_context"]["tokens_recognised"], "{:.1f}")
        num("FontPrint", "yes" if e30["decisions"]["font_independent_for_print"] else "no")
        num("FontHands", "yes" if e30["decisions"]["extends_to_handwriting_styles"] else "no")
        num("FontTrainCPU", e30["fit"]["train_cpu_seconds"], "{:,.0f}")
    # the same losses as a guessing game: 2^bits equally likely characters
    for tag, key in (("Count", "CountSystemBits"), ("Both", None), ("Big", "SuffixBits"), ("Neural", "TLastBits"), ("Counts", "KNBits")):
        if key and key in N:
            num(f"Choices{tag}", 2 ** float(N[key]), "{:.0f}")
    e37 = load("e37_combined_experts/result.json")
    if e37:
        num("BothBits", e37["bits"]["combined"])
        num("BothGain", e37["gain"]["combined"], "{:.3f}")
        num("BothShare", 100 * e37["gain"]["share_of_sum"], "{:.0f}")
        num("ChoicesBoth", 2 ** e37["bits"]["combined"], "{:.0f}")
    num("ChoicesNone", 22298, "{:,d}")
    e39, e33 = load("e39_reading_eye/result.json") or load("e39_reading_eye/partial.json"), load("e33_one_layer/result.json") or load("e33_one_layer/partial.json")
    design = load("e39_reading_eye/design.json")
    if design:
        num("EyeDevMean", 100 * design["development_mean"], "{:.0f}")
        num("EyeDevRaw", 100 * design["raw_pixels_mean"], "{:.0f}")
    tags = (("Noto Serif Regular", "Serif"), ("ZCOOL QingKe HuangYou", "Display"), ("Zhi Mang Xing", "CursiveA"), ("Liu Jian Mao Cao", "CursiveB"), ("handwriting", "Hand"),
            ("oracle bone", "Oracle"), ("bronze", "Bronze"), ("seal", "Seal"), ("Spring and Autumn", "Spring"), ("Warring States", "Warring"), ("clerical", "Clerical"))
    if e39:
        for name, tag in tags:
            R = e39["forms"].get(name)
            if not R:
                continue
            for reader, rt in (("raw_pixels", "Raw"), ("eye", "Alone"), ("eye_with_context", "Context"), ("eye_examples", "Examples"), ("eye_examples_with_context", "ExamplesContext")):
                if reader in R["readers"]:
                    v = R["readers"][reader]
                    num(f"Eye{tag}{rt}Tokens", 100 * v["tokens_recognised"], "{:.1f}")
                    num(f"Eye{tag}{rt}Above", v["minus_canonical"]["mean"], "{:.2f}")
                    if "images_recognised" in v:
                        num(f"Eye{tag}{rt}Images", 100 * v["images_recognised"], "{:.1f}")
        if "describe_canonical_cpu_seconds" in e39:
            num("EyeCPU", e39["describe_canonical_cpu_seconds"] + e39["store_examples_cpu_seconds"], "{:.0f}")
            num("EyeLength", e39["description_length"], "{:d}")
    e40 = load("e40_eye_pose/result.json") or load("e40_eye_pose/partial.json")
    if e40 and e40.get("faces"):
        Fa = list(e40["faces"].values())
        med = lambda key, what: 100 * float(np.median([v["readers"][key][what] for v in Fa]))
        num("FreshFaces", len(Fa), "{:d}")
        num("FreshRaw", med("raw_pixels", "tokens_recognised"), "{:.0f}")
        num("FreshEye", med("eye", "tokens_recognised"), "{:.0f}")
        num("FreshEyeChars", med("eye", "characters_recognised"), "{:.0f}")
        num("FreshContext", med("eye_with_context", "tokens_recognised"), "{:.1f}")
        above = np.array([v["readers"]["eye_with_context"]["minus_canonical"]["mean"] for v in Fa])
        num("FreshWithin", int((above <= 0.20).sum()), "{:d}")
        num("FreshAboveMedian", float(np.median(above)), "{:.2f}")
        num("FreshBetter", sum(v["readers"]["eye"]["tokens_recognised"] > v["readers"]["e39_eye"]["tokens_recognised"] for v in Fa), "{:d}")
        num("FreshWorst", 100 * min(v["readers"]["eye_with_context"]["tokens_recognised"] for v in Fa), "{:.0f}")
        num("FreshNinety", sum(v["readers"]["eye_with_context"]["tokens_recognised"] >= 0.9 for v in Fa), "{:d}")
    hp = HERE / "figures/handpage.json"
    if hp.exists():
        H = json.loads(hp.read_text())
        num("HandPageChars", H["characters"], "{:d}")
        num("HandPageCells", H["handwritten_cells"], "{:d}")
        num("HandPageRight", 100 * H["read_right_with_stored_examples"], "{:.0f}")
        num("HandPagePrint", 100 * H["read_right_from_print_alone"], "{:.0f}")
    e42 = load("e42_eye_consistency/result.json")
    if e42:
        S = e42["summary"]
        num("PoolMedianBefore", 100 * S["median_tokens"]["e40"], "{:.1f}")
        num("PoolMedian", 100 * S["median_tokens"]["pooled"], "{:.1f}")
        num("PoolBetter", S["faces_read_better"], "{:d}")
        num("PoolWorse", S["faces_read_worse_by_more_than_a_point"], "{:d}")
        num("PoolWithin", S["faces_within_0p20_bits"], "{:d}")
        num("PoolNinetySeven", S["faces_at_97_or_more"], "{:d}")
        best = max(e42["faces"].values(), key=lambda v: v["pooled"]["tokens_recognised"])
        num("PoolBest", 100 * best["pooled"]["tokens_recognised"], "{:.1f}")
    e45 = load("e45_eye_page_rate/result.json")
    if e45:
        S = e45["summary"]
        num("RateFaces", S["faces"], "{:d}")
        num("RateWorse", S["pooled_worse_than_first_by_more_than_a_point"], "{:d}")
        num("RateBetter", S["pooled_better_than_first"], "{:d}")
        num("RateMedianBefore", 100 * S["earlier_median_tokens"]["first"], "{:.1f}")
        num("RateMedian", 100 * S["earlier_median_tokens"]["pooled"], "{:.1f}")
        num("RateWithin", S["earlier_within_0p20_bits"]["pooled"], "{:d}")
        num("RateNinetySeven", S["earlier_at_97_or_more"]["pooled"], "{:d}")
        num("RateFreshBefore", 100 * S["fresh_median_tokens"]["first"], "{:.1f}")
        num("RateFresh", 100 * S["fresh_median_tokens"]["pooled"], "{:.1f}")
        D = e45["earlier"]["DelaGothicOne-Regular.ttf"]
        num("RateDelaBefore", 100 * D["first"]["tokens_recognised"], "{:.0f}")
        num("RateDela", 100 * D["pooled"]["tokens_recognised"], "{:.0f}")
        num("RateDecision", "yes" if e45["decisions"]["the_base_rate_was_the_fault"] else "no")
    e46 = load("e46_eye_one_hand/result.json")
    if e46:
        S = e46["summary"]
        num("HandFirst", 100 * S["median_tokens"]["first"], "{:.1f}")
        num("HandSettled", 100 * S["median_tokens"]["settled"], "{:.1f}")
        num("HandGainMin", 100 * S["smallest_change"], "{:.1f}")
        num("HandAboveFirst", S["median_bits_above"]["first"], "{:.2f}")
        num("HandAboveSettled", S["median_bits_above"]["settled"], "{:.2f}")
        num("HandPages", S["pages"], "{:d}")
        num("HandWithin", S["pages_within_half_a_bit"], "{:d}")
    e44 = load("e44_eye_selfcheck2/result.json")
    if e44:
        S = e44["summary"]
        num("CheckFaces", S["faces"], "{:d}")
        num("CheckMedianBefore", 100 * S["median_tokens"]["first"], "{:.1f}")
        num("CheckMedian", 100 * S["median_tokens"]["checked"], "{:.1f}")
        num("CheckWorse", S["checked_worse_than_first_by_more_than_a_point"], "{:d}")
        num("CheckBetter", S["checked_better_than_first"], "{:d}")
        num("CheckWithin", S["faces_within_0p20_bits"]["checked"], "{:d}")
        num("CheckDecision", "yes" if e44["decisions"]["gets_used_to_a_typeface_safely"] else "no")
    if e33:
        for name, tag in tags:
            R = e33["forms"].get(name)
            if not R:
                continue
            for reader, rt in (("e30_layer", "Before"), ("layer", "Alone"), ("layer_with_context", "Context")):
                v = R["readers"][reader]
                num(f"Net{tag}{rt}Tokens", 100 * v["tokens_recognised"], "{:.1f}")
                num(f"Net{tag}{rt}Above", v["minus_canonical"]["mean"], "{:.2f}")
                if "images_recognised" in v:
                    num(f"Net{tag}{rt}Images", 100 * v["images_recognised"], "{:.1f}")
        if "fit" in e33:
            num("NetCPU", e33["fit"]["train_cpu_seconds"] + (e30["fit"]["train_cpu_seconds"] if e30 else 0), "{:,.0f}")
    e36 = load("e36_suffix_memory_2p27/result.json")
    if e36:
        num("SuffixTwiceBits", e36["bits"], "{:.3f}")
        num("SuffixTwiceGain", -e36["minus_e14"]["mean"], "{:.3f}")
        num("SuffixTwiceOverHalf", -e36["minus_e31"]["mean"], "{:.3f}")
        num("SuffixTwiceShare", 100 * e36["matched_share"], "{:.0f}")
        num("SuffixTwiceSeconds", e36["suffix_array_build_cpu_seconds"] + e36["query_cpu_seconds"], "{:.0f}")
    ch = load("e12_zh/chunk.json")
    if ch:
        num("ChunkGain", -ch["chunk_minus_G"]["all"]["mean"], "{:.3f}")
    mf = load("e12_zh/multiform.json")
    if mf:
        num("MultiGap", mf["serif_minus_face"]["all"]["mean"], "{:.2f}")
        num("MultiGapOne", mf["g_reference"]["gap"], "{:.2f}")
        num("MultiHours", mf["train_seconds"] / 3600, "{:.1f}")
    e47 = load("e47_english/result.json")
    if e47:
        L, S = e47["language"], e47["summary"]
        num("EnChars", e47["characters"]["train"] / 1e6, "{:.1f}")
        num("EnDistinct", e47["characters"]["distinct"], "{:,d}")
        num("EnCounts", L["count_system"], "{:.3f}")
        num("EnBits", L["with_copy_memory"], "{:.3f}")
        num("EnCopyGain", S["copy_memory_gain"], "{:.3f}")
        num("EnPageGain", S["page_image_gain"], "{:.3f}")
        num("EnUprightFirst", 100 * S["median_first_upright"], "{:.1f}")
        num("EnUpright", 100 * S["median_settled_upright"], "{:.1f}")
        num("EnRaw", 100 * S["median_raw_upright"], "{:.1f}")
        num("EnFaces", sum("Italic" not in k for k in e47["faces"]), "{:d}")
        it = [v["italic"] for v in S["italic_against_upright"].values()]
        num("EnItalicLow", 100 * min(it), "{:.0f}")
        num("EnItalicHigh", 100 * max(it), "{:.0f}")
    e48 = load("e48_page_slant/result.json")
    if e48:
        S = e48["summary"]
        num("SlantItalicBefore", 100 * S["italic_median"]["before"], "{:.1f}")
        num("SlantItalicAfter", 100 * S["italic_median"]["after"], "{:.1f}")
        num("SlantChineseBefore", 100 * S["chinese_median"]["before"], "{:.1f}")
        num("SlantChineseAfter", 100 * S["chinese_median"]["after"], "{:.1f}")
    e49 = load("e49_page_decides/result.json") or load("e49_page_decides/partial.json")
    if e49 and len(e49["chinese"]) == 11:
        L, C = e49["latin"], e49["chinese"]
        med = lambda rows, key: 100 * float(np.median([r[key] for r in rows]))
        up, it, sd = ([v for v in L.values() if v["kind"] == k] for k in ("upright", "italic", "script or display"))
        num("DecFaces", len(L), "{:d}")
        num("DecTextFaces", len(up) + len(it), "{:d}")
        num("DecScriptFaces", len(sd), "{:d}")
        for tag, rows in (("Upright", up), ("Italic", it), ("Script", sd)):
            num(f"Dec{tag}First", med(rows, "first"), "{:.1f}")
            num(f"Dec{tag}Before", med(rows, "e45"), "{:.1f}")
            num(f"Dec{tag}", med(rows, "page_decides_slant"), "{:.2f}")
            num(f"Dec{tag}NoSlant", med(rows, "page_decides"), "{:.2f}")
        num("DecItalicSlantOnly", med(it, "e45_slant"), "{:.1f}")
        num("DecItalicSlantBetter", sum(v["e45_slant"] > v["e45"] for v in it), "{:d}")
        num("DecItalicFaces", len(it), "{:d}")
        num("DecTextBetter", sum(v["page_decides_slant"] > v["e45"] for v in up + it), "{:d}")
        num("DecItalicNoAny", med(it, "without_any_sign"), "{:.1f}")
        num("DecScriptNoAny", med(sd, "without_any_sign"), "{:.1f}")
        num("DecScriptNoBoth", med(sd, "without_both_sides"), "{:.1f}")
        num("DecChineseFaces", len(C), "{:d}")
        num("DecChineseFirst", med(C.values(), "first"), "{:.1f}")
        num("DecChineseBefore", med(C.values(), "e45"), "{:.1f}")
        num("DecChinese", med(C.values(), "page_decides"), "{:.2f}")
        num("DecChineseBetter", sum(v["page_decides"] > v["e45"] for v in C.values()), "{:d}")
        num("DecChineseLow", 100 * min(v["page_decides"] for v in C.values()), "{:.1f}")
        for tag, name in (("Cursive", "Dancing Script"), ("Black", "UnifrakturMaguntia"), ("Caps", "Bebas Neue")):
            num(f"Dec{tag}First", 100 * L[name]["first"], "{:.0f}")
            num(f"Dec{tag}Before", 100 * L[name]["e45"], "{:.0f}")
            num(f"Dec{tag}", 100 * L[name]["page_decides_slant"], "{:.2f}" if L[name]["page_decides_slant"] >= 0.995 else "{:.1f}")
        num("DecWorstFall", 100 * max(max(v["first"] - v["page_decides"], v["first_slant"] - v["page_decides_slant"]) for v in [*L.values(), *C.values()]), "{:.1f}")
        num("DecSeconds", float(np.median([v["cpu_seconds_slant"]["page_decides"] for v in L.values()])), "{:.0f}")
    e51 = load("e51_hand_from_print/result.json")
    if e51:
        S, P = e51["summary"], e51["pages"]
        num("PrintFirst", 100 * S["print_alone"]["first"], "{:.1f}")
        num("PrintBefore", 100 * S["print_alone"]["e45"], "{:.1f}")
        num("PrintDecides", 100 * S["print_alone"]["page_decides"], "{:.1f}")
        num("PrintLowest", 100 * S["print_alone"]["lowest_page"], "{:.1f}")
        num("PrintPages", len(P), "{:d}")
        num("PrintEye", 100 * float(np.median([v["print_alone"]["forms_named_by_the_eye"] for v in P.values()])), "{:.0f}")
        num("StoredFirst", 100 * S["stored_examples"]["first"], "{:.1f}")
        num("StoredBefore", 100 * S["stored_examples"]["e45"], "{:.1f}")
        num("StoredDecides", 100 * S["stored_examples"]["page_decides"], "{:.1f}")
    forms = load("e51_hand_from_print/forms_analysis.json")
    if forms:
        R = forms["by_occurrences"]
        lab = lambda r: str(r["occurrences"][0]) if r["occurrences"][0] == r["occurrences"][1] else (f"{r['occurrences'][0]}--{r['occurrences'][1]}" if r["occurrences"][0] < 65 else "65+")
        series = [("after the page decides", "vizblue", "*", [100 * r["share_of_forms_read"] for r in R]),
                  ("after, where the right character was not among the eye's sixteen", "vizaqua", "square*", [100 * (r["share_read_where_truth_was_not_among_16"] or 0) for r in R]),
                  ("at first reading", "vizorange", "diamond*", [100 * r["share_of_tokens_read_at_first"] for r in R])]
        num("FormsOnce", series[0][3][0], "{:.0f}")
        num("FormsOnceFirst", series[2][3][0], "{:.0f}")
        num("FormsFive", series[0][3][3], "{:.0f}")
        num("FormsFiveUnknown", series[1][3][3], "{:.0f}")
        num("FormsCount", forms["forms"], "{:,d}")
        plots = "\n".join("\\addplot[%s, line width=1.1pt, mark=%s, mark size=2.1pt, mark options={draw=white, line width=0.5pt, fill=%s}] coordinates {%s};\n\\addlegendentry{%s}"
                           % (c, m, c, coords(enumerate([round(v, 1) for v in y])), name) for name, c, m, y in series)
        (FIG / "fig_forms.tex").write_text(r"""\definecolor{vizblue}{HTML}{257DE0}\definecolor{vizorange}{HTML}{F47230}\definecolor{vizaqua}{HTML}{00B894}
\begin{tikzpicture}
\begin{axis}[width=92mm, height=52mm, ymin=0, ymax=100, xmin=-0.4, xmax=%d.4, axis lines=left, axis line style={draw=black!25}, tick style={draw=none},
  ymajorgrids, grid style={draw=black!10}, tick label style={font=\sffamily\scriptsize}, label style={font=\sffamily\scriptsize},
  xlabel={times the form occurs on the page}, ylabel={handwritten forms read (\%%)}, xtick={%s}, xticklabels={%s},
  legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.5,-0.3)}, anchor=north, legend cell align=left}]
%s
\node[font=\sffamily\tiny, anchor=south east] at (axis cs:0.05,%.1f) {%.0f\%%};
\node[font=\sffamily\tiny, anchor=north east] at (axis cs:0.05,%.1f) {%.0f\%%};
\node[font=\sffamily\tiny, anchor=south] at (axis cs:3,%.1f) {%.0f\%%};
\end{axis}
\end{tikzpicture}
""".replace("\\\\", "\\") % (len(R) - 1, ",".join(str(i) for i in range(len(R))), ",".join(lab(r) for r in R), plots,
                              series[0][3][0] + 1, series[0][3][0], series[2][3][0] - 1, series[2][3][0], series[0][3][3] + 1.5, series[0][3][3]))
    e50 = load("e50_page_length/result.json")
    if e50:
        S = e50["summary"]
        T, I, IC, SD, F1, F2 = S["text"]["D"], S["italic"]["D"], S["italic"]["C"], S["script_or_display"]["D"], S["first_reading"]["text"], S["first_reading"]["script_or_display"]
        num("LenFaces", len(e50["faces"]), "{:d}")
        num("LenPages", S["pages"], "{:,d}")
        num("LenFirst", 100 * F1["64"]["mean"], "{:.1f}")
        num("LenLineMedian", 100 * T["64"]["median"], "{:.0f}")
        num("LenLine", 100 * T["64"]["mean"], "{:.1f}")
        num("LenLineShare", 100 * T["64"]["share_at_98_or_more"], "{:.0f}")
        num("LenFour", 100 * T["256"]["mean"], "{:.1f}")
        num("LenFourShare", 100 * T["256"]["share_at_98_or_more"], "{:.0f}")
        num("LenItalicWith", 100 * I["256"]["mean"], "{:.1f}")
        num("LenItalicWithout", 100 * IC["256"]["mean"], "{:.1f}")
        num("LenScriptFirst", 100 * F2["64"]["mean"], "{:.0f}")
        num("LenScriptLine", 100 * SD["64"]["median"], "{:.0f}")
        num("LenScriptFour", 100 * SD["256"]["median"], "{:.1f}")
        num("LenScriptSixteen", 100 * SD["1024"]["median"], "{:.1f}")
        num("LenScriptSixteenMean", 100 * SD["1024"]["mean"], "{:.1f}")
        num("LenFalls", round(S["share_falling_a_point_below_first"] * S["pages"]), "{:d}")
        cs = [str(c) for c in e50["characters"]]
        line = lambda tab, key: coords((i, round(100 * tab[c][key], 1)) for i, c in enumerate(cs))
        (FIG / "fig_length.tex").write_text(r"""\definecolor{vizblue}{HTML}{257DE0}\definecolor{vizorange}{HTML}{F47230}
\begin{tikzpicture}
\begin{axis}[width=92mm, height=52mm, ymin=50, ymax=100, xmin=-0.3, xmax=%d.3, axis lines=left, axis line style={draw=black!25}, tick style={draw=none},
  ymajorgrids, grid style={draw=black!10}, tick label style={font=\sffamily\scriptsize}, label style={font=\sffamily\scriptsize},
  xlabel={characters on the page (64 is one line)}, ylabel={characters read, mean (\%%)}, xtick={%s}, xticklabels={%s},
  legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.5,-0.3)}, anchor=north, legend cell align=left, legend columns=2, column sep=6pt}]
\addplot[vizblue, line width=1.1pt, mark=*, mark size=2.1pt, mark options={draw=white, line width=0.5pt, fill=vizblue}] coordinates {%s};
\addlegendentry{text faces, after the page decides}
\addplot[vizblue, line width=1.1pt, densely dashed, mark=o, mark size=1.8pt, mark options={solid}] coordinates {%s};
\addlegendentry{text faces, first reading}
\addplot[vizorange, line width=1.1pt, mark=square*, mark size=2.1pt, mark options={draw=white, line width=0.5pt, fill=vizorange}] coordinates {%s};
\addlegendentry{script and display faces, after}
\addplot[vizorange, line width=1.1pt, densely dashed, mark=square, mark size=1.8pt, mark options={solid}] coordinates {%s};
\addlegendentry{script and display faces, first reading}
\node[font=\sffamily\tiny, anchor=north west] at (axis cs:0,%.1f) {%.1f\%%};
\node[font=\sffamily\tiny, anchor=north west] at (axis cs:0,%.1f) {%.1f\%%};
\end{axis}
\end{tikzpicture}
""".replace("\\\\", "\\") % (len(cs) - 1, ",".join(str(i) for i in range(len(cs))), ",".join(f"{int(c):,}".replace(",", "{,}") for c in cs), line(T, "mean"), line(F1, "mean"), line(SD, "mean"), line(F2, "mean"),
                              100 * T["64"]["mean"] - 1.0, 100 * T["64"]["mean"], 100 * SD["64"]["mean"] - 1.5, 100 * SD["64"]["mean"]))
    e52 = load("e52_old_scripts/result.json")
    if e52:
        S, O = e52["summary"], e52["old"]
        sp, ss = S["old"]["print_alone"], S["old"]["stored_examples"]
        num("OldFirst", 100 * sp["median_first"], "{:.0f}")
        num("OldBefore", 100 * sp["median_e50_rule"], "{:.1f}")
        num("OldPrint", 100 * sp["median_with_the_change"], "{:.1f}")
        num("OldLowest", 100 * sp["lowest_with_the_change"], "{:.1f}")
        num("OldStoredBefore", 100 * ss["median_e50_rule"], "{:.1f}")
        num("OldStored", 100 * ss["median_with_the_change"], "{:.1f}")
        hard = [v["print_alone"] for v in O.values() if v["share_of_page"] >= 0.45]
        num("OldHardStages", len(hard), "{:d}")
        num("OldHardBeforeLow", 100 * min(v["e50_rule"] for v in hard), "{:.0f}")
        num("OldHardBeforeHigh", 100 * max(v["e50_rule"] for v in hard), "{:.0f}")
        num("OldHardLow", 100 * min(v["with_the_change"] for v in hard), "{:.0f}")
        num("OldHardHigh", 100 * max(v["with_the_change"] for v in hard), "{:.0f}")
        num("OldWorstLoss", 100 * sp["largest_loss"], "{:.1f}")
        num("HandTwoBefore", 100 * S["hand"]["median_e50_rule"], "{:.1f}")
        num("HandTwo", 100 * S["hand"]["median_with_the_change"], "{:.1f}")
        num("OldLatinLoss", 100 * S["latin_largest_loss"], "{:.2f}")
        num("OldLatinHolds", "held" if e52["predictions"]["latin_no_harm"] else "failed")
    e53 = load("e53_line_reading/result.json")
    if e53:
        S = e53["summary"]
        num("LineFaces", len(e53["faces"]), "{:d}")
        num("LinePages", S["upright"]["pages"] + S["italic"]["pages"], "{:d}")
        num("LineUprightFirst", 100 * S["upright"]["first_median"], "{:.1f}")
        num("LineUpright", 100 * S["upright"]["after_median"], "{:.1f}")
        num("LineUprightShare", 100 * S["upright"]["share_at_95_or_more"], "{:.0f}")
        num("LineItalicFirst", 100 * S["italic"]["first_median"], "{:.1f}")
        num("LineItalic", 100 * S["italic"]["after_median"], "{:.1f}")
        num("LineBetter", 100 * S["share_of_pages_better_at_the_end"], "{:.0f}")
    e54 = load("e54_line_cuts/result.json")
    if e54:
        U, I = e54["summary"]["upright"], e54["summary"]["italic"]
        num("CutFaces", len(e54["faces"]), "{:d}")
        num("CutPages", U["pages"] + I["pages"], "{:d}")
        num("CutUprightFirst", 100 * U["first_median"], "{:.1f}")
        num("CutUpright", 100 * U["median"], "{:.1f}")
        num("CutUprightShare", 100 * U["share_at_95_or_more"], "{:.0f}")
        num("CutItalicFirst", 100 * I["first_median"], "{:.1f}")
        num("CutItalic", 100 * I["median"], "{:.1f}")
        num("CutGainUpright", 100 * (U["same_pages"]["changed_mean"] - U["same_pages"]["e53_reader_mean"]), "{:.1f}")
        num("CutGainItalic", 100 * (I["same_pages"]["changed_mean"] - I["same_pages"]["e53_reader_mean"]), "{:.1f}")
        num("CutLowest", 100 * min(U["lowest_page"], I["lowest_page"]), "{:.0f}")
    e55 = load("e55_page_image/result.json")
    if e55:
        A = e55["summary"]["all"]
        num("PageFaces", len(e55["faces"]), "{:d}")
        for tag, size in (("Small", "18"), ("A", "28"), ("B", "36"), ("C", "48")):
            num(f"Page{tag}", 100 * A[size]["median"], "{:.1f}")
        num("PageSmallMean", 100 * A["18"]["mean"], "{:.1f}")
        num("WholePageDecision", "yes" if e55["decisions"]["reads_a_page_image_at_any_size"] else "no")
    e57 = load("e57_layers_of_signs/result.json")
    if e57:
        t, d = e57["test"], e57["differences"]
        num("LayLetters", t["letters"])
        num("LayLettersPlain", t["letters_without_copy"])
        num("LayJoined", t["joined"]["copy"])
        num("LayImage", t["joined"]["image"])
        num("LayGain", -d["joined_minus_letters"]["mean"])
        num("LayGainLo", -d["joined_minus_letters"]["hi"])
        num("LayGainHi", -d["joined_minus_letters"]["lo"])
        num("LayGainPercent", 100 * (-d["image_joined_minus_letters"]["mean"]) / t["letters"], "{:.0f}")
        num("LayImageGain", -d["image_minus_none"]["mean"])
        num("LayShuffled", d["shuffled_minus_none"]["mean"])
        num("LayCopyWord", -d["copy_at_word_layer"]["mean"], "{:.4f}")
        num("LayCopyLetter", -d["copy_at_letter_layer"]["mean"], "{:.2f}")
        num("LayNew", 100 * t["new_words"], "{:.1f}")
        num("LayWordBetter", 100 * t["share_of_words_where_word_route_is_better"], "{:.0f}")
        num("LayWordBits", t["word_route_bits_per_word_on_known"]["image"], "{:.2f}")
        num("LayLetterWordBits", t["letters_bits_per_word_on_known"], "{:.2f}")
        num("LayWords", t["words"], "{:,d}")
        num("LayChars", t["characters"] / 1e6, "{:.2f}")
        num("LayTrainWords", e57["training"]["words"] / 1e6, "{:.1f}")
        num("LayDistinct", e57["training"]["distinct_words"], "{:,d}")
        num("LayMinutes", e57["seconds"] // 60, "{:d}")
        num("LayShare", e57["share_letter_route"], "{:g}")
    e58 = load("e58_signs_above_the_character/result.json")
    if e58:
        t, d = e58["test"], e58["differences"]
        num("SignChars", t["character_system"])
        num("SignAlone", t["sign_system"])
        num("SignJoined", t["joined"])
        num("SignGain", -d["joined_minus_characters"]["mean"])
        num("SignGainLo", -d["joined_minus_characters"]["hi"])
        num("SignGainHi", -d["joined_minus_characters"]["lo"])
        num("SignInside", 100 * t["share_of_text_inside_signs"], "{:.0f}")
        num("SignFound", sum(e58["signs_found"]), "{:,d}")
        num("SignHeld", sum(bool(v) for v in e58["predictions"].values()), "{:d}")
    e59 = load("e59_pixels_only_learner/result.json")
    if e59:
        for tag, r in zip(("Serif", "Sans"), e59["faces"].values()):
            num(f"Pix{tag}Face", r["face"])
            num(f"Pix{tag}Forms", r["forms"], "{:,d}")
            num(f"Pix{tag}Cut", r["forms_cut_in_two"], "{:,d}")
            num(f"Pix{tag}Purity", 100 * r["purity"], "{:.1f}")
            num(f"Pix{tag}Signs", r["from_images"]["signs_alone"])
            num(f"Pix{tag}Joined", r["from_images"]["joined"])
            num(f"Pix{tag}Text", r["from_text"]["joined"])
            num(f"Pix{tag}TextLetters", r["from_text"]["signs_alone"])
            num(f"Pix{tag}Loss", r["from_images"]["joined"] - r["from_text"]["joined"])
            num(f"Pix{tag}Table", r["table_bits_per_character"])
            num(f"Pix{tag}WithTable", r["from_images_with_table"])
            num(f"Pix{tag}Pieces", r["pieces"], "{:,d}")
        num("PixChars", next(iter(e59["faces"].values()))["training_characters"] / 1e6, "{:.2f}")
        num("PixHeld", sum(bool(v) for v in e59["predictions"].values()), "{:d}")
        num("PixPredictions", len(e59["predictions"]), "{:d}")
        num("PixDecision", "yes" if e59["decisions"]["learned_from_page_images_alone"] else "no")
    aj = HERE / "figures/alphabet.json"
    if aj.exists():
        J = json.loads(aj.read_text())
        num("AlphaFace", J["face"])
        num("AlphaForms", J["forms"], "{:,d}")
        num("AlphaShown", J["shown"], "{:d}")
        num("AlphaShownShare", 100 * J["shown_share_of_pieces"], "{:.0f}")
        num("AlphaShownCut", J["shown_cut"], "{:d}")
        num("AlphaWords", J["distinct_words"], "{:,d}")
    e56 = load("e56_camera_page/result.json")
    if e56:
        S = e56["summary"]
        kinds = [f["kind"] for f in e56["faces"].values()]
        num("CamFaces", len(kinds), "{:d}")
        num("CamUprightFaces", kinds.count("upright"), "{:d}")
        num("CamItalicFaces", kinds.count("italic"), "{:d}")
        for tag, lv in (("Clean", "clean"), ("Mild", "mild"), ("Medium", "medium"), ("Heavy", "heavy")):
            A = S[lv]["all"]
            num(f"Cam{tag}", 100 * A["median"], "{:.1f}")
            num(f"Cam{tag}Mean", 100 * A["mean"], "{:.1f}")
            num(f"Cam{tag}Share", 100 * A["at_95_or_more"], "{:.0f}")
            num(f"Cam{tag}Lowest", 100 * A["lowest"], "{:.0f}")
            num(f"Cam{tag}First", 100 * S[lv]["first"]["median"], "{:.1f}")
            num(f"Cam{tag}Floor", S[lv]["floor_mean"], "{:.2f}")
            num(f"Cam{tag}Control", 100 * S[lv]["control"]["median"], "{:.1f}")
            num(f"Cam{tag}ControlFound", 100 * S[lv]["control"]["lines_found"], "{:.0f}")
            num(f"Cam{tag}Found", 100 * S[lv]["lines_found"], "{:.0f}")
        num("CamHeavyBelow", 100 * S["heavy"]["all"]["below_90"], "{:.0f}")
        num("CamHeavyUpright", 100 * S["heavy"]["upright"]["median"], "{:.1f}")
        num("CamHeavyItalic", 100 * S["heavy"]["italic"]["median"], "{:.1f}")
        num("CamTiltError", max(S[lv]["tilt_error_largest"] for lv in ("mild", "medium", "heavy")), "{:.2f}")
        damaged = [f["pages"][lv]["control"]["lines_found"] == e56["lines"] for f in e56["faces"].values() for lv in ("mild", "medium", "heavy")]
        num("CamControlDamaged", sum(damaged), "{:d}")
        num("CamDamagedPages", len(damaged), "{:d}")
        num("CamHeld", sum(bool(v) for v in e56["predictions"].values()), "{:d}")
        num("CamPredictions", len(e56["predictions"]), "{:d}")
        num("CamDecision", "yes" if e56["decisions"]["reads_a_page_as_this_camera_gives_it"] else "no")
    e80 = load("e80_trained_engine_same_pages/result.json")
    if e80:  # the trained engine on the pages of E56: its better setting at each level, the page scored as one string
        S = e80["summary"]
        num("EngName", "Tesseract " + e80["engine"][0].split()[-1])
        for tag, lv in (("Clean", "clean"), ("Mild", "mild"), ("Medium", "medium"), ("Heavy", "heavy")):
            b = S[lv][S[lv]["better_setting"]]["as_page"]
            num(f"Eng{tag}", 100 * b["median"], "{:.1f}")
            num(f"Eng{tag}Share", 100 * b["at_95_or_more"], "{:.0f}")
        num("EngEasyGap", max(abs(100 * S[lv]["reader_minus_engine"]["medians"]) for lv in ("clean", "mild", "medium")), "{:.1f}")
        num("EngHeavyDefault", 100 * S["heavy"]["default"]["as_page"]["median"], "{:.1f}")
        num("EngHeavyBest", 100 * max(f["pages"]["heavy"][t]["as_page"] for f in e80["faces"].values() for t in e80["settings"]), "{:.1f}")
        num("EngHeavyLines", sum(f["pages"]["heavy"]["block"]["lines"] == 24 for f in e80["faces"].values()), "{:d}")
        g = S["heavy"]["reader_minus_engine"]["as_page"]
        num("EngHeavyGap", 100 * g["median"], "{:.0f}")
        num("EngHeavyGapLo", 100 * g["lo"], "{:.0f}")
        num("EngHeavyGapHi", 100 * g["hi"], "{:.0f}")
        num("EngHeld", sum(bool(v) for v in e80["predictions"].values()), "{:d}")
        num("EngPredictions", len(e80["predictions"]), "{:d}")
    e80b = load("e80b_trained_engine_prepared_pages/result.json")
    if e80b:  # the same engine given each page as the reader prepares it
        S = e80b["summary"]
        for tag, lv in (("Clean", "clean"), ("Mild", "mild"), ("Medium", "medium"), ("Heavy", "heavy")):
            b = S[lv][S[lv]["better_setting"]]["as_page"]
            num(f"Prep{tag}", 100 * b["median"], "{:.1f}")
            num(f"Prep{tag}Share", 100 * b["at_95_or_more"], "{:.0f}")
        num("PrepHeavyLowest", 100 * S["heavy"][S["heavy"]["better_setting"]]["as_page"]["lowest"], "{:.0f}")
        num("PrepHeavyBelow", 100 * S["heavy"][S["heavy"]["better_setting"]]["as_page"]["below_90"], "{:.0f}")
        g = S["heavy"]["reader_minus_engine"]["as_page"]
        num("PrepHeavyGap", 100 * g["median"], "{:+.1f}")
        num("PrepHeavyGapLo", 100 * g["lo"], "{:+.1f}")
        num("PrepHeavyGapHi", 100 * g["hi"], "{:+.1f}")
        num("PrepHeld", sum(bool(v) for v in e80b["predictions"].values()), "{:d}")
        num("PrepPredictions", len(e80b["predictions"]), "{:d}")
        num("PrepLead", e80b["decisions"]["the_readers_lead_at_the_heavy_level_is"])
    cj = HERE / "figures/camera.json"
    if cj.exists():
        J = json.loads(cj.read_text())
        num("CamShowFace", J["face"].replace("-", " "))
        notes = []
        for tag, lv in (("Medium", "medium"), ("Heavy", "heavy")):
            v = J["levels"][lv]
            num(f"CamShow{tag}", 100 * v["after"], "{:.1f}")
            notes.append(f"at the {lv} level {v['shown_wrong']} of the {v['shown_characters']} characters shown are wrong and the whole page was read at {100 * v['after']:.1f}\\%" if v["shown_wrong"] is not None
                         else f"at the {lv} level the reader found {v['lines_found']} lines where there are 24, which by the registered rule scores zero")
        num("CamShowNote", "; ".join(notes))
        num("CamShowChars", J["levels"]["medium"]["shown_characters"], "{:d}")
    lj = HERE / "figures/lines.json"
    if lj.exists():
        J = json.loads(lj.read_text())
        for tag, v in zip(("Upright", "Italic"), J.values()):
            num(f"LineShow{tag}First", 100 * v["first"], "{:.1f}")
            num(f"LineShow{tag}", 100 * v["after"], "{:.1f}")
    hp = HERE / "figures/handprint.json"
    if hp.exists():
        H = json.loads(hp.read_text())
        num("HandprintFirst", 100 * H["first"], "{:.0f}")
        num("HandprintAfter", 100 * H["after"], "{:.1f}")
        num("HandprintShown", H["shown"]["handwritten"], "{:d}")
        num("HandprintShownFirst", H["shown"]["first_right"], "{:d}")
        num("HandprintShownAfter", H["shown"]["after_right"], "{:d}")
    shown = HERE / "figures/decides.json"
    if shown.exists():
        D = json.loads(shown.read_text())
        num("ShowChars", D["characters"], "{:d}")
        for tag, v in zip(("Italic", "Black", "Cursive"), D["faces"].values()):
            num(f"Show{tag}First", 100 * v["first"], "{:.0f}")
            num(f"Show{tag}", 100 * v["after"], "{:.1f}")
    c4 = load("e12_zh/chunk4.json")
    if c4:
        num("FourBits", c4["bpc"]["all"])
        num("FourMinusOne", c4["four_minus_G"]["all"]["mean"])
        num("FourMinusOneLo", c4["four_minus_G"]["all"]["lo"])
        num("FourMinusOneHi", c4["four_minus_G"]["all"]["hi"])
        num("FourMinusTwo", c4["four_minus_two"]["all"]["mean"])
        num("FourSeconds", c4["seconds_per_update"], "{:.2f}")
    e13 = load("e13_cuneiform/summary.json")
    if e13:
        g, k = e13["G_minus_T"], e13["knn_family"]
        num("CunGlyphUnseen", -g["0"]["mean"], "{:.1f}")
        num("CunGlyphRare", -g["1-9"]["mean"], "{:.1f}")
        num("CunGlyphMid", g["100-999"]["mean"], "{:.1f}")
        num("CunFamily", 100 * k["G"], "{:.1f}")
        num("CunFamilyBase", 100 * k["base_rate"], "{:.1f}")
        num("CunFamilyTable", 100 * k["T_on_seen"], "{:.1f}")
    # ---------------- against a trained network (MiniMind), and the view mixer
    mini = load("minimind_baseline/first_scores.json")
    if mini:
        own = [m for m in mini["minimind"] if m["text"] == "test_own.txt"][0]
        num("MiniOwn", own["bits_per_character"])
        num("MiniParams", own["parameters"] / 1e6, "{:.0f}")
        num("MiniOursOwn", mini["ours_trained_on_minimind_text"]["own"]["bits_per_character"])
    e60, e62 = load("e60_network_plus_memory/result.json"), load("e62_online_mixer/result.json")
    if e60:
        b, d = e60["bits_per_character"], e60["differences"]
        num("PairNetwork", b["network"])
        num("PairMemory", b["memory"])
        num("PairJoined", b["one_share"])
        num("PairGain", -d["one_share_minus_network"]["mean"])
        num("PairGainLo", -d["one_share_minus_network"]["hi"])
        num("PairGainHi", -d["one_share_minus_network"]["lo"])
        num("PairBetter", b["better_of_the_two"])
        num("PairMemoryCPU", e60["memory_cpu_seconds"], "{:.0f}")
        num("PairHeld", sum(bool(v) for v in e60["predictions"].values()), "{:d}")
    if e62:
        b, d = e62["bits_per_character"], e62["differences"]
        num("UnitNetwork", b["network"])
        num("UnitMemory", b["memory"])
        num("UnitShare", b["one_share"])
        num("UnitUnit", b["unit"])
        num("UnitGain", -d["unit_minus_one_share"]["mean"])
        num("UnitBetter", b["better_of_the_two"])
    e64, fix = load("e64_view_mixer/result.json"), load("e64_view_mixer/unknown_characters.json")
    tj, ahead = load("e64_view_mixer/token_level_join.json"), load("e64_view_mixer/where_the_network_is_ahead.json")
    miss = load("minimind_baseline/what_counting_misses.json")
    if e64 and fix and tj and ahead:
        T = e64["texts"]
        add = dict(en=fix["texts"]["en"]["added_bits_per_character"], zh=0.0, mm=fix["texts"]["mm"]["added_bits_per_character"])  # characters the training text never showed, charged 20.09 bits each
        for tag, k in (("En", "en"), ("Zh", "zh"), ("Mm", "mm")):
            a, d = T[k]["arms"], T[k]["arm_minus_main"]
            num(f"Mix{tag}", a["main"]["bits_per_character"] + add[k])
            num(f"Mix{tag}Frozen", a["frozen"]["bits_per_character"] + add[k])
            num(f"Mix{tag}Ref", T[k]["reference"])
            num(f"Mix{tag}Counts", e64["count_system"][k])
            num(f"Mix{tag}BelowCounts", e64["count_system"][k] - a["main"]["bits_per_character"] - add[k], "{:.2f}")
            num(f"Mix{tag}Cpu", a["main"]["cpu_seconds"], "{:.0f}")
            num(f"Mix{tag}Views", a["main"]["views"], "{:d}")
            num(f"Mix{tag}Likeness", d["frequency"]["mean"])
            num(f"Mix{tag}Passage", d["no_passage"]["mean"])
            num(f"Mix{tag}Learning", d["frozen"]["mean"], "{:.2f}")
            num(f"Mix{tag}Chars", T[k]["characters"]["test"], "{:,d}")
            if "no_content" in d:
                num(f"Mix{tag}Content", d["no_content"]["mean"])
        dz = T["zh"]["arm_minus_main"]
        num("MixShape", -dz["shape_minus_frequency"]["mean"])
        num("MixShapeLo", -dz["shape_minus_frequency"]["hi"])
        num("MixShapeHi", -dz["shape_minus_frequency"]["lo"])
        num("MixShapeBits", T["zh"]["arms"]["shape"]["bits_per_character"])
        num("MixFreqBits", T["zh"]["arms"]["frequency"]["bits_per_character"])
        num("MixBothBits", T["zh"]["arms"]["both"]["bits_per_character"])
        num("MixUnknownEn", fix["texts"]["en"]["unknown_characters"], "{:d}")
        num("MixUnknownMm", fix["texts"]["mm"]["unknown_characters"], "{:d}")
        # the join with MiniMind, done validly: the learner reads MiniMind's tokens (scripts/e64_token_join.py)
        tt, reg = tj["test"], tj["test"]["registered_share"]
        num("MixNet", tt["network_bits_per_character"])
        num("MixTokenLearner", tt["learner_bits_per_character"])
        num("MixJoined", reg["joined_bits_per_character"])
        num("MixJoinGain", -reg["joined_minus_network"]["mean"])
        num("MixJoinGainLo", -reg["joined_minus_network"]["hi"])
        num("MixJoinGainHi", -reg["joined_minus_network"]["lo"])
        num("MixJoinInvalid", tj["as_registered_for_comparison"]["gain"])
        num("MixBetterOfTwo", tt["better_of_the_two_at_each_token"])
        num("MixLearnerBetter", 100 * tt["share_of_tokens_where_the_learner_is_better"], "{:.0f}")
        num("MixAbove", T["mm"]["arms"]["main"]["bits_per_character"] + add["mm"] - tt["network_bits_per_character"], "{:.2f}")
        pc = fix["predictions_corrected"]
        num("MixDecision", "Yes" if (pc["english"] and pc["chinese_wikipedia"] and pc["minimind_text"]) else "Not by the registered rule")
        num("MixHeld", sum(bool(v) for v in pc.values()), "{:d}")
        num("MixPredictions", len(pc), "{:d}")
        place, old = ahead["tables"][0]["rows"], {r["kind"]: r for r in ahead["tables"][1]["rows"]}
        for tag, r in (("Start", place[0]), ("Late", place[2]), ("End", place[3]), ("Old", old["stands earlier"]), ("New", old["new to the passage"])):
            num(f"Gap{tag}Mixer", r["mixer_bits_per_token"], "{:.2f}")
            num(f"Gap{tag}Net", r["network_bits_per_token"], "{:.2f}")
        num("GapNewShare", ahead["tables"][1]["rows"][1]["gap_in_bits_per_character_of_the_whole_slice"] / (ahead["mixer_bits_per_character"] - ahead["network_bits_per_character"]) * 100, "{:.0f}")
        if miss:
            rows = miss["tables"][0]["rows"]
            num("MissStartMixer", rows[0]["mixer_bits_per_character"], "{:.2f}")
            num("MissStartNet", rows[0]["network_bits_per_character"], "{:.2f}")
            num("MissLateMixer", rows[2]["mixer_bits_per_character"], "{:.2f}")
            num("MissLateNet", rows[2]["network_bits_per_character"], "{:.2f}")
        bars = [("count system", [e64["count_system"][k] for k in ("en", "zh", "mm")], GREY), ("reference compressor", [T[k]["reference"] for k in ("en", "zh", "mm")], ORANGE),
                ("view mixer, frozen", [T[k]["arms"]["frozen"]["bits_per_character"] + add[k] for k in ("en", "zh", "mm")], PURPLE), ("view mixer", [T[k]["arms"]["main"]["bits_per_character"] + add[k] for k in ("en", "zh", "mm")], BLUE)]
        plots = "\n".join("\\addplot[fill=%s!70, draw=%s] coordinates {%s};" % (c, c, coords(zip(("English", "Wikipedia", "MiniMind"), [round(x, 3) for x in v]))) for _, v, c in bars)
        xs = ["0--15", "16--63", "64--255", "256+"]
        where = r"""\begin{axis}[at={(0.56\linewidth,0)}, width=0.47\linewidth, height=42mm, clip=false, symbolic x coords={%s}, xtick=data, ymin=0, ymax=6.6, xlabel={characters into the passage}, ylabel={bits per token},
  legend style={at={(0.03,0.03)}, anchor=south west, draw=none, fill=none, font=\sffamily\tiny}, legend cell align=left, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}]
\addplot[mark=*, mark size=1.3pt, thick, color=%s] coordinates {%s};
\addplot[mark=square*, mark size=1.3pt, thick, color=%s] coordinates {%s};
\legend{view mixer, MiniMind}
\node[font=\sffamily\scriptsize\bfseries, anchor=north west] at (rel axis cs:-0.22,1.12) {b};
\end{axis}""" % (",".join(xs), BLUE, coords(zip(xs, [round(r["mixer_bits_per_token"], 3) for r in place])), RED, coords(zip(xs, [round(r["network_bits_per_token"], 3) for r in place])))
        (FIG / "fig_mixer.tex").write_text((r"""\begin{tikzpicture}
\begin{axis}[width=0.52\linewidth, height=42mm, clip=false, ybar, area legend, bar width=4.2pt, symbolic x coords={English,Wikipedia,MiniMind}, xtick=data, enlarge x limits=0.25, ymin=0, ymax=7.4, ylabel={bits per character},
  legend style={at={(0.02,0.98)}, anchor=north west, draw=none, fill=none, font=\sffamily\tiny}, legend cell align=left, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}]
%s
\legend{%s}
\node[font=\sffamily\scriptsize\bfseries, anchor=north west] at (rel axis cs:-0.2,1.12) {a};
\end{axis}
%s
\end{tikzpicture}
""" % (plots, ", ".join("{%s}" % n for n, _, _ in bars), where)).replace("\\", "\\"))
    e67 = load("e67_sentence_structure/result.json")
    if e67:
        L, J = e67["learners"], e67["joined_with_minimind"]
        for tag, k in (("Zh", "zh"), ("Mm", "mm"), ("Tok", "tok")):
            a, d = L[k]["arms"], L[k]["minus_none"]
            num(f"Str{tag}None", a["none"]["bits_per_character"])
            num(f"Str{tag}Found", a["found"]["bits_per_character"])
            num(f"Str{tag}Given", a["given"]["bits_per_character"])
            num(f"Str{tag}Gain", -d["found"]["mean"])
            num(f"Str{tag}GainGiven", -d["given"]["mean"])
            num(f"Str{tag}Share", 100 * L[k]["share_of_the_given_gain"], "{:.0f}")
        num("StrJoinNone", J["gain_over_the_network"]["none"])
        num("StrJoinFound", J["gain_over_the_network"]["found"])
        num("StrHeld", sum(bool(v) for v in e67["predictions"].values()), "{:d}")
        num("StrPredictions", len(e67["predictions"]), "{:d}")
        num("StrDecision", "Yes" if e67["decisions"]["the_state_of_a_sentence_can_be_found_and_counted_on"] else "Not by the registered rule")
    e65 = load("e65_view_mixer_at_scale/result.json")
    if e65:
        sl, nw, tl = e65["slice"], e65["network"], e65["token_learner"]
        num("ScaleChars", e65["stream"]["characters"] / 1e6, "{:.0f}")
        num("ScaleBefore", sl["read_after_characters"] / 1e6, "{:.0f}")
        num("ScaleSlice", sl["bits_per_character"])
        num("ScaleSliceSmall", sl["in_e64_after_two_percent"])
        num("ScaleAbove", sl["bits_per_character"] - nw["network_bits_per_character"], "{:.2f}")
        num("ScaleToken", tl["bits_per_character_on_the_slice"])
        num("ScaleTokenAbove", tl["bits_per_character_on_the_slice"] - nw["network_bits_per_character"], "{:.2f}")
        num("ScaleTokenSmall", tl["in_e64_after_two_percent"])
        num("ScaleJoined", nw["joined_bits_per_character"])
        num("ScaleJoinGain", -nw["joined_minus_network"]["mean"])
        num("ScaleJoinGainLo", -nw["joined_minus_network"]["hi"])
        num("ScaleJoinGainHi", -nw["joined_minus_network"]["lo"])
        num("ScaleShare", nw["share_of_the_learner"], "{:g}")
        num("ScaleLearnerBetter", 100 * nw["share_of_tokens_where_the_learner_is_better"], "{:.0f}")
        num("ScaleHours", e65["cost"]["cpu_seconds"] / 3600, "{:.1f}")
        num("ScaleTokenHours", tl["cpu_seconds"] / 3600, "{:.1f}")
        num("ScalePeak", e65["cost"]["peak_gb"], "{:.1f}")
        num("ScaleHeld", sum(bool(v) for v in e65["predictions"].values()), "{:d}")
        num("ScalePredictions", len(e65["predictions"]), "{:d}")
        cv = sorted((int(k), v) for k, v in e65["curve_on_the_slice"].items())
        num("ScaleFirst", cv[0][1])
        for k, v in cv:  # the slice after 2^k characters: ScaleAtXX ... ScaleAtXXVIII
            num("ScaleAt" + {20: "XX", 21: "XXI", 22: "XXII", 23: "XXIII", 24: "XXIV", 25: "XXV", 26: "XXVI", 27: "XXVII", 28: "XXVIII"}[int(np.log2(k))], v)
        num("ScaleLast", cv[-1][1])
        num("ScaleLastStep", cv[-2][1] - cv[-1][1])
        num("ScaleDecision", "Yes" if e65["decisions"]["one_pass_local_learning_keeps_improving_at_the_baselines_scale"] else "Not by the registered rule")
        pts = [(round(float(np.log2(n)), 3), round(v, 3)) for n, v in cv]
        here = (round(float(np.log2(sl["read_after_characters"])), 3), round(sl["bits_per_character"], 3))
        built = load("e70_best_learner_at_scale/result.json")  # E70's token learner on the same slice, in place
        built_mark = "\\addplot[only marks, mark=o, mark size=2.0pt, thick, color=%s] coordinates {%s};\n" % (GREEN, coords([(here[0], round(tl["bits_per_character_on_the_slice"], 3))]))
        built_legend = ", {tokens as signs: counted views}"
        if built:
            built_mark += "\\addplot[only marks, mark=square*, mark size=1.7pt, color=%s] coordinates {%s};\n" % (GREEN, coords([(here[0], round(built["e70"]["slice_bits_per_character"], 3))]))
            built_legend += ", {memory used better, passage superposed}"
        full = load("e74_field_at_scale/result.json")  # E74: the same with the learned field
        if built and full:
            built_mark += "\\addplot[only marks, mark=triangle*, mark size=2.3pt, color=%s] coordinates {%s};\n" % (GREEN, coords([(here[0], round(full["e74"]["slice_bits_per_character"], 3))]))
            built_legend += ", {with the learned field}"
        (FIG / "fig_scale.tex").write_text(r"""\begin{tikzpicture}
\begin{axis}[width=\linewidth, height=54mm, xlabel={characters of MiniMind's text read before the slice}, ylabel={bits per character on the slice}, ymin=2, ymax=4.4, xmin=19.6, xmax=29.1,
  xtick={20,22,24,26,28}, xticklabels={1M,4M,16M,64M,256M}, legend style={at={(0.03,0.2)}, anchor=south west, draw=none, fill=none, font=\sffamily\tiny, row sep=-2pt}, legend cell align=left,
  tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}]
\addplot[mark=*, mark size=1.3pt, thick, color=%s] coordinates {%s};
\addplot[only marks, mark=diamond*, mark size=2.4pt, color=%s] coordinates {%s};
\addplot[thick, dashed, color=%s, domain=19.6:29.1, forget plot] {%s};
\node[font=\sffamily\tiny, anchor=south west, inner sep=1.5pt] at (rel axis cs:0.03,0.14) {MiniMind, trained on the whole text};
%s\legend{{characters as signs, after the first $2^k$}, {characters as signs, in place}%s}
\end{axis}
\end{tikzpicture}
""".replace("\\\\", "\\") % (BLUE, coords(pts), BLUE, coords([here]), RED, round(nw["network_bits_per_character"], 3), built_mark, built_legend))
    ops = load("minimind_baseline/operations_per_token.json")
    if ops:
        num("OpsLearner", round(ops["learner_e65"]["operations_per_token"], -3), "{:,.0f}")
        num("OpsNetwork", ops["network"]["operations_per_token_to_train"] / 1e6, "{:.0f}")
        num("OpsRatio", round(ops["ratio_to_train"]["e65"], -2), "{:,.0f}")
        if "e70" in ops["ratio_to_train"]:
            num("OpsRatioBuilt", round(ops["ratio_to_train"]["e70"], -2), "{:,.0f}")
        if "e70_with_learned_field" in ops["ratio_to_train"]:
            num("OpsRatioField", round(ops["ratio_to_train"]["e70_with_learned_field"], -2), "{:,.0f}")
            num("OpsField", round(ops["learner_e70_with_learned_field"]["operations_per_token"], -3), "{:,.0f}")
    reach = load("minimind_baseline/network_by_context_length.json")
    if reach:  # development: how far back the network's lead reaches
        byk = sorted((int(k), v) for k, v in reach["by_context_length"].items())
        num("ReachLearner", reach["full_context"]["learner"], "{:.2f}")
        num("ReachNetwork", reach["full_context"]["network"], "{:.2f}")
        for k, v in byk:
            num("ReachK" + "ABCDEFGHIJ"[int(np.log2(k))], v, "{:.2f}")
        num("ReachPositions", reach["positions"], "{:,d}")
        (FIG / "fig_reach.tex").write_text(r"""\begin{tikzpicture}
\begin{axis}[width=\linewidth, height=48mm, xmode=log, log basis x=2, xlabel={tokens of context given to MiniMind}, ylabel={bits per token}, ymin=2, ymax=11.5,
  xtick={1,2,4,8,16,32,64,128}, xticklabels={1,2,4,8,16,32,64,128}, legend style={at={(0.97,0.97)}, anchor=north east, draw=none, fill=none, font=\sffamily\tiny}, legend cell align=left,
  tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}]
\addplot[mark=*, mark size=1.3pt, thick, color=%s] coordinates {%s};
\addplot[thick, dashed, color=%s, domain=1:128] {%s};
\legend{{MiniMind, given the last $k$ tokens}, {the learner (counted views), whole passage}}
\end{axis}
\end{tikzpicture}
""".replace("\\\\", "\\") % (RED, " ".join(f"({k},{v:.3f})" for k, v in byk), BLUE, round(reach["full_context"]["learner"], 3)))
    e68 = load("e68_memory_used_better/result.json")
    if e68 and "full" in e68["arms"]:
        A = e68["arms"]
        num("UseFullStretch", -A["full"]["stretch_minus_e65"]["mean"], "{:.3f}")
        num("UseCpuRatio", A["full"]["cpu_seconds"] / A["e65"]["cpu_seconds"], "{:.2f}")
        num("UseHalfSlice", A["half"]["slice_bits_per_character"])
        num("UseHalfStretch", -A["half"]["stretch_minus_e65"]["mean"], "{:.3f}")
        num("UseSlice", A["full"]["slice_bits_per_character"])
        num("UseSliceBase", A["e65"]["slice_bits_per_character"])
        num("UseJoined", A["full"]["joined_with_minimind_bits_per_character"])
        num("UseJoinGain", A["full"]["gain_over_minimind"])
        num("UseHeld", sum(bool(v) for v in e68["predictions"].values()), "{:d}")
        num("UsePredictions", len(e68["predictions"]), "{:d}")
    e69 = load("e69_passage_superposed/result.json")
    if e69:
        D = e69["differences"]
        num("BagTok", -D["tok_bag_minus_plain"]["mean"], "{:.3f}")
        num("BagTokLo", -D["tok_bag_minus_plain"]["hi"], "{:.3f}")
        num("BagTokHi", -D["tok_bag_minus_plain"]["lo"], "{:.3f}")
        num("BagChr", -D["chr_bag_minus_plain"]["mean"], "{:.3f}")
        num("BagChrLo", -D["chr_bag_minus_plain"]["hi"], "{:.3f}")
        num("BagChrHi", -D["chr_bag_minus_plain"]["lo"], "{:.3f}")
        num("BagBoth", -D["tok_both_minus_plain"]["mean"], "{:.3f}")
        num("BagHeld", sum(bool(v) for v in e69["predictions"].values()), "{:d}")
        num("BagPredictions", len(e69["predictions"]), "{:d}")
    e70 = load("e70_best_learner_at_scale/result.json")
    if e70:
        E7, B7 = e70["e70"], e70["e65"]
        num("BuiltSlice", E7["slice_bits_per_character"])
        num("BuiltSliceBase", B7["slice_bits_per_character"])
        num("BuiltSliceDiff", -e70["slice_minus_e65"]["mean"], "{:.3f}")
        num("BuiltStretch", -e70["stretch_minus_e65"]["mean"], "{:.3f}")
        num("BuiltJoined", E7["joined_with_minimind_bits_per_character"])
        num("BuiltJoinGain", E7["gain_over_minimind"])
        num("BuiltJoinGainLo", E7["gain_over_minimind_interval"]["lo"])
        num("BuiltJoinGainHi", E7["gain_over_minimind_interval"]["hi"])
        num("BuiltAboveMini", E7["slice_bits_per_character"] - e70["minimind_bits_per_character"])
        num("BuiltCpuRatio", E7["cpu_seconds"] / B7["cpu_seconds"], "{:.2f}")
        num("BuiltHours", E7["cpu_seconds"] / 3600, "{:.1f}")
        num("BuiltPeak", E7["peak_gb"], "{:.1f}")
        num("BuiltHeld", sum(bool(v) for v in e70["predictions"].values()), "{:d}")
        num("BuiltPredictions", len(e70["predictions"]), "{:d}")
    e74 = load("e74_field_at_scale/result.json")
    if e74:
        F4, P4 = e74["e74"], e74["e70"]
        num("FullSlice", F4["slice_bits_per_character"])
        num("FullSliceDiff", -e74["slice_minus_e70"]["mean"], "{:.3f}")
        num("FullStretch", -e74["stretch_minus_e70"]["mean"], "{:.3f}")
        num("FullStretchFirst", -e74["by_block_of_2_26_tokens"][0], "{:.3f}")
        num("FullStretchLast", -e74["by_block_of_2_26_tokens"][-1], "{:.3f}")
        num("FullJoinGain", F4["gain_over_minimind"])
        num("FullJoinGainLo", F4["gain_over_minimind_interval"]["lo"])
        num("FullJoinGainHi", F4["gain_over_minimind_interval"]["hi"])
        num("FullAboveMini", F4["slice_bits_per_character"] - e74["minimind_bits_per_character"], "{:.2f}")
        num("FullCpuRatio", F4["cpu_seconds"] / P4["cpu_seconds"], "{:.2f}")
        num("FullHours", F4["cpu_seconds"] / 3600, "{:.1f}")
        num("FullPeak", F4["peak_gb"], "{:.1f}")
        num("FullHeld", sum(bool(v) for v in e74["predictions"].values()), "{:d}")
        num("FullPredictions", len(e74["predictions"]), "{:d}")
    e72 = load("e72_field_of_meaning/result.json")
    if e72:
        D7, A7 = e72["differences"], e72["arms"]
        num("FieldGain", -D7["field_minus_plain"]["mean"], "{:.3f}")
        num("FieldOnBag", -D7["field_bag_minus_bag"]["mean"], "{:.3f}")
        num("FieldBoth", -D7["field_bag_minus_plain"]["mean"], "{:.3f}")
        num("FieldThird", -D7["field_minus_plain_third_quarter"]["mean"], "{:.3f}")
        num("FieldLast", -D7["field_minus_plain_last_quarter"]["mean"], "{:.3f}")
        num("FieldCpu", A7["tok_field"]["cpu_seconds"] / A7["tok_plain"]["cpu_seconds"], "{:.2f}")
        num("FieldPeak", A7["tok_field"]["peak_gb"], "{:.1f}")
        num("FieldHeld", sum(bool(v) for v in e72["predictions"].values()), "{:d}")
        num("FieldPredictions", len(e72["predictions"]), "{:d}")
    e73 = load("e73_vectors_learned/result.json")
    if e73:
        D3, A3 = e73["differences"], e73["arms"]
        num("LearnGain", -D3["learn_minus_field"]["mean"], "{:.3f}")
        num("LearnBagGain", -D3["learn_bag_minus_field_bag"]["mean"], "{:.3f}")
        num("LearnPlain", -D3["learn_minus_plain"]["mean"], "{:.3f}")
        num("LearnBagPlain", -D3["learn_bag_minus_plain"]["mean"], "{:.3f}")
        num("LearnThird", -D3["learn_minus_field_third_quarter"]["mean"], "{:.3f}")
        num("LearnLast", -D3["learn_minus_field_last_quarter"]["mean"], "{:.3f}")
        num("LearnCpu", A3["tok_learn"]["cpu_seconds"] / A3["tok_field"]["cpu_seconds"], "{:.2f}")
        num("LearnHeld", sum(bool(v) for v in e73["predictions"].values()), "{:d}")
        num("LearnPredictions", len(e73["predictions"]), "{:d}")
    e75 = load("e75_wider_vectors/result.json")
    if e75:
        D5, A5 = e75["differences"], e75["arms"]
        num("WideGain", -D5["wide_minus_learn"]["mean"], "{:.3f}")
        num("WidePlain", -D5["wide_minus_plain"]["mean"], "{:.3f}")
        num("WideCpu", A5["tok_wide"]["cpu_seconds"] / A5["tok_learn"]["cpu_seconds"], "{:.2f}")
        num("WideHeld", sum(bool(v) for v in e75["predictions"].values()), "{:d}")
        num("WidePredictions", len(e75["predictions"]), "{:d}")
    e76 = load("e76_sign_gains/result.json")
    if e76:
        D6, A6 = e76["differences"], e76["arms"]
        num("GainVsWide", -D6["gain_minus_wide"]["mean"], "{:.3f}")
        num("GainPlain", -D6["gain_minus_plain"]["mean"], "{:.3f}")
        num("GainPeak", A6["tok_gain"]["peak_gb"], "{:.1f}")
        num("GainWidePeak", A6["tok_wide"]["peak_gb"], "{:.1f}")
        num("GainCpu", A6["tok_gain"]["cpu_seconds"] / A6["tok_wide"]["cpu_seconds"], "{:.2f}")
        num("GainHeld", sum(bool(v) for v in e76["predictions"].values()), "{:d}")
        num("GainPredictions", len(e76["predictions"]), "{:d}")
    e77, e78 = load("e77_pair_vectors/result.json"), load("e78_scale_vectors/result.json")
    if e77:
        D7, A7 = e77["differences"], e77["arms"]
        num("SignPairGain", -D7["pairs_minus_gain"]["mean"], "{:.3f}")
        num("SignPairPlain", -D7["pairs_minus_plain"]["mean"], "{:.3f}")
        num("SignPairThird", -D7["pairs_minus_gain_third_quarter"]["mean"], "{:.3f}")
        num("SignPairLast", -D7["pairs_minus_gain_last_quarter"]["mean"], "{:.3f}")
        num("SignPairCpu", A7["tok_pairs"]["cpu_seconds"] / A7["tok_gain"]["cpu_seconds"], "{:.2f}")
        num("SignPairMoreGb", A7["tok_pairs"]["peak_gb"] - A7["tok_gain"]["peak_gb"], "{:.2f}")
        num("SignPairHeld", sum(bool(v) for v in e77["predictions"].values()), "{:d}")
        num("SignPairPredictions", len(e77["predictions"]), "{:d}")
    if e78:
        D8, A8 = e78["differences"], e78["arms"]
        num("SvecGain", -D8["svec_minus_pairs"]["mean"], "{:.3f}")
        num("ResetGain", -D8["svec_reset_minus_svec"]["mean"], "{:.3f}")
        num("SvecBoth", -D8["svec_reset_minus_pairs"]["mean"], "{:.3f}")
        num("ResetPlain", -D8["svec_reset_minus_plain"]["mean"], "{:.3f}")
        num("SvecCpu", A8["tok_svec"]["cpu_seconds"] / A8["tok_pairs"]["cpu_seconds"], "{:.2f}")
        num("SvecMoreGb", A8["tok_svec"]["peak_gb"] - A8["tok_pairs"]["peak_gb"], "{:.2f}")
        num("SvecHeld", sum(bool(v) for v in e78["predictions"].values()), "{:d}")
        num("SvecPredictions", len(e78["predictions"]), "{:d}")
    if e77 and e78 and e76:
        num("LaterSteps", -(e78["arms"]["tok_svec_reset"]["bits_per_token"] - e76["arms"]["tok_gain"]["bits_per_token"]), "{:.3f}")
    if e72 and e73 and e75:  # the field's steps: bits per token below the learner without a field, tokens 2^25 to 2^26
        plain = e72["arms"]["tok_plain"]["bits_per_token"]
        e76 = load("e76_sign_gains/result.json")
        steps = [("passage superposed, no field", e72["arms"]["tok_bag"]["bits_per_token"], GREY),
                 ("field, images fixed beforehand", e72["arms"]["tok_field"]["bits_per_token"], GREEN),
                 ("images learned while reading", e73["arms"]["tok_learn"]["bits_per_token"], GREEN),
                 ("images twice as wide", e75["arms"]["tok_wide"]["bits_per_token"], GREEN)]
        if e76:
            steps.append(("read through each sign's gains", e76["arms"]["tok_gain"]["bits_per_token"], GREEN))
        if e77:
            steps.append(("an image for each pair of signs", e77["arms"]["tok_pairs"]["bits_per_token"], GREEN))
        if e77 and e78:
            steps += [("an image for each time scale", e78["arms"]["tok_svec"]["bits_per_token"], GREEN),
                      ("cleared where a passage ends", e78["arms"]["tok_svec_reset"]["bits_per_token"], GREEN)]
        rows = [(n, plain - v, c) for n, v, c in steps]
        plots = "\n".join("\\addplot[fill=%s, draw=none] coordinates {(%.3f,%d)};" % (c, g, len(rows) - 1 - i) for i, (_, g, c) in enumerate(rows))
        labels = ",".join("{" + n + "}" for n, _, _ in reversed(rows))
        (FIG / "fig_field.tex").write_text(r"""\begin{tikzpicture}
\begin{axis}[width=0.62\linewidth, height=54mm, xbar, bar shift=0pt, xmin=0, xmax=0.68, xtick={0,0.2,0.4,0.6}, bar width=4.5pt, ytick={%s}, yticklabels={%s},
  xlabel={bits per token below the learner without a field},
  nodes near coords={\pgfmathprintnumber[fixed, fixed zerofill, precision=3, assume math mode=true]{\pgfplotspointmeta}}, nodes near coords style={font=\sffamily\tiny, text=black}, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, enlarge y limits=0.12, axis x line*=bottom, axis y line*=left]
%s
\end{axis}
\end{tikzpicture}
""" % (",".join(str(i) for i in range(len(rows))), labels, plots))
    pg = HERE / "figures/passage.json"
    if pg.exists() and e64:
        G = json.loads(pg.read_text())
        num("PassMixerFirst", G["quarters"][0]["mixer"], "{:.2f}")
        num("PassNetFirst", G["quarters"][0]["network"], "{:.2f}")
        num("PassMixerLast", G["quarters"][3]["mixer"], "{:.2f}")
        num("PassNetLast", G["quarters"][3]["network"], "{:.2f}")
        num("PassMixerSurer", 100 * G["share_of_tokens_where_the_mixer_was_surer"], "{:.0f}")
    from e66_figure import write_e66
    write_e66(EV, FIG, num)
    from make_interactions_figure import write as write_interactions
    write_interactions(num)  # what two past signs say of the next one, by distance
    from make_main_figures import write as write_main
    write_main(num, N)  # the main text's diagram, reading summary, arithmetic on a token, counts of proofs
    hc = EV / "e66_training_beside_the_mixer/heldout_composition.json"
    if hc.exists():  # what E66's held-out text is made of
        H = json.loads(hc.read_text())
        num("HeldLatin", 100 * H["held_out"]["share_of_latin_letters"], "{:.0f}")
        num("HeadChinese", 100 * H["along_the_file"][0]["share_of_chinese_characters"], "{:.0f}")

    from make_like_text_figure import write as write_like_text
    write_like_text(num)  # E66b, setting A: trained alone, joined afterwards, trained beside, on held-out lines
    # E79e measures two different thresholds on the prefix using the same early neural checkpoints.
    directory = EV / "e79_learner_over_like_text"
    small_bytes = (directory / "result_24_only.json").read_bytes()
    small = json.loads(small_bytes)
    early = json.loads((directory / "qualified_early_crossings.json").read_bytes())
    if hashlib.sha256(small_bytes).hexdigest() != early["partial_sha256"]:
        raise ValueError("The early crossing receipt binds a different E79 result")
    for setting, tag in (("A", "Prefix"), ("B", "Full")):
        target = small["against_the_network"][setting]["learner_bits_per_character"]
        crossing = early[setting]["counting_learner"]
        if target != crossing["target_bpc"]:
            raise ValueError("E79 and E79e use different loss thresholds")
        num("Cross" + tag + "Loss", target)
        lo, hi = crossing["network_to_learner_operations"]
        num("Cross" + tag + "Lo", lo, "{:.1f}")
        num("Cross" + tag + "Hi", hi, "{:.1f}")
    num("CrossFullTokens", small["train_tokens"] / 1e6, "{:.1f}")
    memory = early["A"]["frozen_memory"]
    num("CrossMemoryViews", early["frozen_memory_accounting"]["views"], "{:d}")
    num("CrossMemoryLoss", memory["target_bpc"], "{:.4f}")
    for edge, point, ratio in zip(("Lo", "Hi"), memory["checkpoints"],
                                  memory["network_to_learner_operations"], strict=True):
        num("CrossMemorySeconds" + edge, point["trained_seconds"], "{:.1f}")
        num("CrossMemoryNetLoss" + edge, point["test_bpc"], "{:.4f}")
        num("CrossMemoryOps" + edge, ratio, "{:,.0f}")
    from make_blur_figure import write as write_blur
    write_blur(num)  # counted views in which the farthest sign is known by a few bits (development, and E89 when it has a result)
    from make_price_figure import write as write_price
    write_price(num)  # what a count pays for its contexts: single views as counted, in hindsight, and the price (IlmTheory/Price.lean)

    e71 = load("e71_beside_the_mixer_on_cpu/result.json")
    if e71:  # a small network trained beside the learner, and alone and joined afterwards
        num("BesideJoin", e71["end"]["beside_joined"], "{:.3f}")
        num("BesideApart", e71["end"]["plain_joined_with_the_mixer"], "{:.3f}")
        num("BesideNet", e71["end"]["beside_network_alone"], "{:.2f}")
        num("BesidePlainNet", e71["end"]["plain_network_alone"], "{:.2f}")
        num("BesideMixer", e71["end"]["mixer_alone"], "{:.2f}")
        num("BesideHeld", sum(bool(v) for v in e71["predictions"].values()), "{:d}")
        num("BesidePredictions", len(e71["predictions"]), "{:d}")

    with open(HERE / "numbers.tex", "w") as f:
        f.write("% generated by make_figures.py from the frozen result files; do not edit\n")
        for k, v in sorted(N.items()):
            f.write("\\newcommand{\\n%s}{%s}\n" % (k, v))
        f.write("\\newif\\ifhaveread\\haveread%s\n" % ("true" if e19 else "false"))
        f.write("\\newif\\ifhavelaw\\havelaw%s\n" % ("true" if e22 and e22.get("decision") else "false"))
    print(len(N), "numbers;", "E19" if e19 else "no E19;", "E22 final" if e22 and e22.get("decision") else "E22 partial")


if __name__ == "__main__":
    main()
