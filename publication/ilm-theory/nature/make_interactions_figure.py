"""Figures and table of what past signs say about the next one, by how far back they stand.

The article's figure (figures/fig_interactions.tex, three panels) is drawn from the registered measurement E81
(references/evidence/e81_interactions_finer_grain: pairs at 62, 236 and 247 kinds, three signs at 32 kinds, and the
calibration E81c). The development measurement that preceded it (references/evidence/interactions_by_distance, the frozen
files of scripts/measure_interactions_by_distance.py) is drawn as it was for the supplement
(figures/fig_interactions_dev.tex) and gives ../figures/interactions_table.tex for the long paper. Returns the numbers
the texts quote. Called by make_figures.py; can be run alone.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parents[2] / "references/evidence/interactions_by_distance"
GRAINS = [("english", "English characters", "vizblue", "*"), ("tokens", "Chinese tokens, kinds by place", "vizorange", "square*"),
          ("topics", "Chinese tokens, kinds by topic", "vizaqua", "triangle*")]
SHOWN = [(1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 48), (48, 64)]
FLOOR = 0.001  # below this the difference is inside the noise of the held-out text; drawn in the shaded band at the foot of the panel
DRAWN = 0.0007  # where such a value is drawn


def load():
    out = {}
    for name in ("english", "tokens", "tokens16", "topics", "slot_topic"):
        p = EV / f"{name}.json"
        if p.exists():
            d = json.loads(p.read_text())
            d["by"] = {(q["i"], q["j"]): q for q in d["pairs"]}
            out[name] = d
    return out


E81 = HERE.parents[2] / "references/evidence/e81_interactions_finer_grain"
FINE = [("T64", "%d kinds by place", "vizorange", "square", "dashed"), ("T256", "%d kinds by place", "vizorange", "square*", "solid"),
        ("P256", "%d kinds by topic", "vizaqua", "triangle*", "solid")]
FAR_TRIPLES = [(1, 16, 32), (8, 16, 32), (16, 32, 64)]


def registered(num=None):
    """The article's figure and numbers from the registered measurement (E81) and its calibration (E81c)."""
    if not (E81 / "result.json").exists():
        return False
    R = json.loads((E81 / "result.json").read_text())
    G, H = R["grains"], R["three_signs"]
    cal = json.loads((E81 / "calibration.json").read_text()) if (E81 / "calibration.json").exists() else None
    floor = max(g["detection_level"] for g in cal["grains"].values()) if cal else FLOOR  # an evenly spread interaction below this is not found
    found = min(q["needs_both"] for g in G.values() for q in g["pairs"] if q["needs_both"] > 0)  # the smallest part that was found
    top, drawn, ymin = 0.85 * found, 0.6 * found, 0.4 * found  # the band of pairs at which none was found, below every value found

    def series(name, key):
        return " ".join("(%d,%.5f)" % (q["i"], q[key] if q[key] > 0 else drawn) for q in G[name]["pairs"])

    def panel(key, title, legend):
        plots = "\n".join(
            r"\addplot[%s, %s, mark=%s, mark size=1.2pt, line width=0.9pt, mark options={solid}] coordinates {%s};%s"
            % (c, style, m, series(n, key), (r" \addlegendentry{%s}" % (lab % G[n]["info"]["kinds"])) if legend else "")
            for n, lab, c, m, style in FINE)
        band = ("\\fill[ilmgrey!22] (rel axis cs:0,0) rectangle ({rel axis cs:1,0}|-{axis cs:1,%g});\n"
                "\\node[font=\\sffamily\\tiny, anchor=west, text=ilmgrey!140, inner sep=1.5pt] at (axis cs:0.8,%g) {none found};\n" % (top, drawn))
        if key == "needs_both":
            return "\\nextgroupplot[title={%s}, ylabel={bits per sign}]\n%s%s" % (title, band, plots)
        return ("\\nextgroupplot[title={%s}, ylabel={bits per sign}, ymin=0.005, ytick={0.01,0.1,1}, yticklabels={0.01,0.1,1}, "
                "legend style={at={(1.0,1.0)}, anchor=north east}]\n%s" % (title, plots))

    # three signs: the share of what the three tell that a sum cannot tell, split into what pairs hold and what needs all three
    bars, labels = [], []
    for k, t in enumerate(R["triples_measured"]):
        labels.append("{%s}" % r"$\cdot$".join(str(x) for x in t))
        for name, colour, x0 in (("place32", "vizorange", k - 0.37), ("topic32", "vizaqua", k + 0.03)):
            q = H[name]["triples"][k]
            three = max(100 * q["share_needs_all_three"], 0.0)
            pairs = max(100 * q["share_a_sum_cannot_tell"] - three, 0.0)
            if pairs > 0:
                bars.append(r"\fill[%s!42] (axis cs:%.2f,0) rectangle (axis cs:%.2f,%.3f);" % (colour, x0, x0 + 0.34, pairs))
            if three > 0:
                bars.append(r"\fill[%s] (axis cs:%.2f,%.3f) rectangle (axis cs:%.2f,%.3f);" % (colour, x0, pairs, x0 + 0.34, pairs + three))
    n = len(R["triples_measured"])
    (HERE / "figures/fig_interactions.tex").write_text(r"""\definecolor{vizblue}{HTML}{257DE0}\definecolor{vizorange}{HTML}{F47230}\definecolor{vizaqua}{HTML}{00B894}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=15mm}, width=0.335\linewidth, height=54mm, xmode=log, ymode=log, log basis x=2,
  xmin=0.8, xmax=64, ymin=%(ymin).5f, ymax=4, xtick={1,2,4,8,16,32}, xticklabels={1,2,4,8,16,32}, ytick={0.001,0.01,0.1,1}, yticklabels={0.001,0.01,0.1,1},
  xlabel={signs back to the nearer of the two}, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, title style={font=\sffamily\scriptsize\bfseries, yshift=-3pt},
  axis x line*=bottom, axis y line*=left, ymajorgrids, grid style={ilmgrey!25}, legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.02,0.02)}, anchor=south west, legend cell align=left}]
%(a)s
%(b)s
\end{groupplot}
\begin{axis}[at={(group c2r1.south east)}, anchor=south west, xshift=17mm, width=0.40\linewidth, height=54mm, xmin=-0.6, xmax=%(n)d.6, ymin=0, ymax=62,
  xtick={0,...,%(last)d}, xticklabels={%(labels)s}, x tick label style={font=\sffamily\tiny, rotate=40, anchor=north east, inner sep=1pt}, ytick={0,20,40,60}, yticklabels={0,20,40,60},
  xlabel={the three signs back}, ylabel={share of what the three tell (\%%)}, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize},
  title={c What a sum of three terms cannot say}, title style={font=\sffamily\scriptsize\bfseries, yshift=-3pt}, axis x line*=bottom, axis y line*=left, ymajorgrids, grid style={ilmgrey!25},
  legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.98,0.98)}, anchor=north east, legend cell align=left, legend columns=2, /tikz/every even column/.append style={column sep=1.5mm}}]
\addlegendimage{area legend, fill=vizorange!42, draw=none} \addlegendentry{by place, in pairs}
\addlegendimage{area legend, fill=vizorange, draw=none} \addlegendentry{needs all three}
\addlegendimage{area legend, fill=vizaqua!42, draw=none} \addlegendentry{by topic, in pairs}
\addlegendimage{area legend, fill=vizaqua, draw=none} \addlegendentry{needs all three}
%(bars)s
\end{axis}
\end{tikzpicture}
""" % dict(ymin=ymin, a=panel("told_by_both", "a What two signs say together", True), b=panel("needs_both", "b The part a sum cannot say", False),
           n=n - 1, last=n - 1, labels=",".join(labels), bars="\n".join(bars)))

    if num:
        by = {g: {(q["i"], q["j"]): q for q in G[g]["pairs"]} for g in G}
        near = [(1, 2), (2, 3), (3, 4), (4, 6), (6, 8)]
        far = [(16, 24), (24, 32), (32, 48), (48, 64)]
        for g, tag in (("T64", "Bridge"), ("T256", "Place"), ("P256", "Topic")):
            num(f"Fine{tag}Kinds", G[g]["info"]["kinds"], "{:d}")
            num(f"Fine{tag}NearLo", min(100 * by[g][p]["share"] for p in near), "{:.0f}")
            num(f"Fine{tag}NearHi", max(100 * by[g][p]["share"] for p in near), "{:.0f}")
            num(f"Fine{tag}Near", by[g][(1, 2)]["needs_both"], "{:.2f}")
            num(f"Fine{tag}NearAll", by[g][(1, 2)]["told_by_both"], "{:.2f}")
            for p, name in zip(far, "ABCD"):
                num(f"Fine{tag}Far{name}", 100 * by[g][p]["share"], "{:.1f}")
                num(f"Fine{tag}Far{name}Bits", by[g][p]["needs_both"], "{:.4f}")
                num(f"Fine{tag}Far{name}All", by[g][p]["told_by_both"], "{:.2f}")
        num("FineTopicFarLo", min(100 * by["P256"][p]["share"] for p in far), "{:.1f}")
        num("FineTopicFarHi", max(100 * by["P256"][p]["share"] for p in far), "{:.1f}")
        num("FineTopicFarBitsLo", min(by["P256"][p]["needs_both"] for p in far), "{:.3f}")
        num("FineTopicFarBitsHi", max(by["P256"][p]["needs_both"] for p in far), "{:.3f}")
        num("FineFitTokens", R["fit"] / 1e6, "{:.0f}")
        tri = {g: {tuple(q["back"]): q for q in H[g]["triples"]} for g in H}
        num("FineThreeKinds", H["place32"]["info"]["kinds"], "{:d}")
        num("FineThreeNearPlace", 100 * tri["place32"][(1, 2, 3)]["share_needs_all_three"], "{:.0f}")
        num("FineThreeNearTopic", 100 * tri["topic32"][(1, 2, 3)]["share_needs_all_three"], "{:.0f}")
        num("FineThreeFarMax", max(100 * tri[g][t]["share_needs_all_three"] for g in tri for t in FAR_TRIPLES), "{:.1f}")
        num("FineThreeFarPairsLo", min(100 * tri["topic32"][t]["share_a_sum_cannot_tell"] for t in FAR_TRIPLES), "{:.0f}")
        num("FineThreeFarPairsHi", max(100 * tri["topic32"][t]["share_a_sum_cannot_tell"] for t in FAR_TRIPLES), "{:.0f}")
        num("FineThreeFarPairsBitsLo", min(tri["topic32"][t]["a_sum_cannot_tell"] for t in FAR_TRIPLES), "{:.3f}")
        num("FineThreeFarPairsBitsHi", max(tri["topic32"][t]["a_sum_cannot_tell"] for t in FAR_TRIPLES), "{:.3f}")
        num("FineThreeFarPlaceMax", max(100 * tri["place32"][t]["share_a_sum_cannot_tell"] for t in FAR_TRIPLES), "{:.0f}")
        num("FineHeld", sum(bool(v) for v in R["predictions"].values()), "{:d}")
        num("FinePredictions", len(R["predictions"]), "{:d}")
        if cal:
            num("FineDetect", floor, "{:.3f}")
            num("FineDetectFine", cal["grains"]["T256"]["detection_level"], "{:.4f}")
            rows = [r for r in cal["grains"]["T256"]["rows"] if r["reported"] > 0 and r["planted"] < 0.02]
            num("FineRecoveredLo", min(100 * r["recovered"] for r in rows), "{:.0f}")
            num("FineRecoveredHi", max(100 * r["recovered"] for r in rows), "{:.0f}")
            num("FineCalHeld", sum(bool(v) for v in cal["predictions"].values()), "{:d}")
            num("FineCalPredictions", len(cal["predictions"]), "{:d}")
    return True


E83 = HERE.parents[2] / "references/evidence/e83_order_of_far_signs"
E82 = HERE.parents[2] / "references/evidence/e82_far_window_readings"


def far_row(num=None):
    """The second row of the article's figure: what the order of two signs tells (E83) and, when it exists, what
    readings of the whole far window tell (E82). Writes figures/fig_interactions_far.tex."""
    if not (E83 / "result.json").exists():
        return False
    R = json.loads((E83 / "result.json").read_text())
    G = R["grains"]
    look = [("place", "%d kinds by place", "vizorange", "square*"), ("topic", "%d kinds by topic", "vizaqua", "triangle*")]
    plots = "\n".join(
        r"\addplot[%s, mark=%s, mark size=1.2pt, line width=0.9pt, mark options={solid}] coordinates {%s}; \addlegendentry{%s}"
        % (c, m, " ".join("(%d,%.2f)" % (q["i"], 100 * q["share"]) for q in G[n]["pairs"]), lab % G[n]["kinds"]) for n, lab, c, m in look)
    panels = [r"""\begin{axis}[name=order, width=0.335\linewidth, height=50mm, xmode=log, log basis x=2, xmin=0.8, xmax=64, ymin=-9, ymax=23,
  xtick={1,2,4,8,16,32}, xticklabels={1,2,4,8,16,32}, ytick={-5,0,5,10,15,20}, yticklabels={$-$5,0,5,10,15,20},
  xlabel={signs back to the nearer of the two}, ylabel={share of what the two tell (\%%)}, title={d What their order tells},
  tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, title style={font=\sffamily\scriptsize\bfseries, yshift=-3pt},
  axis x line*=bottom, axis y line*=left, ymajorgrids, grid style={ilmgrey!25},
  legend style={font=\sffamily\tiny, draw=none, fill=none, at={(1.0,1.0)}, anchor=north east, legend cell align=left}]
\draw[ilmgrey!150, line width=0.5pt] (axis cs:0.8,0) -- (axis cs:64,0);
%s
\end{axis}""" % plots]
    (HERE / "figures/fig_interactions_far.tex").write_text(
        "\\definecolor{vizblue}{HTML}{257DE0}\\definecolor{vizorange}{HTML}{F47230}\\definecolor{vizaqua}{HTML}{00B894}\n\\begin{tikzpicture}\n"
        + "\n".join(panels) + "\n\\end{tikzpicture}\n")
    if num:
        by = {g: {(q["i"], q["j"]): q for q in G[g]["pairs"]} for g in G}
        far = [(16, 24), (24, 32), (32, 48), (48, 64)]
        for g, tag in (("place", "Place"), ("topic", "Topic")):
            num(f"Order{tag}Kinds", G[g]["kinds"], "{:d}")
            num(f"OrderNear{tag}", 100 * by[g][(1, 2)]["share"], "{:.0f}")
            num(f"OrderNear{tag}Bits", by[g][(1, 2)]["order_tells"]["bits"], "{:.2f}")
            num(f"OrderNear{tag}All", by[g][(1, 2)]["told_in_order"]["bits"], "{:.2f}")
            num(f"OrderMid{tag}", 100 * by[g][(4, 6)]["share"], "{:.0f}")
            num(f"OrderEight{tag}", 100 * by[g][(8, 12)]["share"], "{:.1f}")
            num(f"OrderBagKeeps{tag}", 100 * (1 - by[g][(1, 2)]["share"]), "{:.0f}")
            num(f"OrderFarWorst{tag}", max(100 * by[g][p]["share"] for p in far), "{:.1f}")
            num(f"OrderPairBag{tag}Lo", min(100 * by[g][p]["needs_both_as_bag"]["bits"] / by[g][p]["told_in_order"]["bits"] for p in far), "{:.1f}")
            num(f"OrderPairBag{tag}Hi", max(100 * by[g][p]["needs_both_as_bag"]["bits"] / by[g][p]["told_in_order"]["bits"] for p in far), "{:.1f}")
        gains = [-by[g][p]["order_tells"]["bits"] for g in G for p in far]
        num("OrderBagAheadLo", min(gains), "{:.4f}")
        num("OrderBagAheadHi", max(gains), "{:.4f}")
        num("OrderPlaceInSumFar", max(by[g][p]["place_tells_in_a_sum"]["bits"] for g in G for p in far), "{:.3f}")
        num("OrderHeld", sum(bool(v) for v in R["predictions"].values()), "{:d}")
        num("OrderPredictions", len(R["predictions"]), "{:d}")
        num("OrderScoreFrom", R["score"][0] / 1e6, "{:.1f}")
    return True


def write(num=None):
    D = load()
    if not all(g[0] in D for g in GRAINS):
        return False
    fig = HERE / "figures"

    def series(name, key):
        return " ".join(f"({i},{D[name]['by'][(i, j)][key] if D[name]['by'][(i, j)][key] >= FLOOR else DRAWN:.4f})" for i, j in SHOWN)

    def panel(key, title, legend):
        plots = "\n".join(
            r"\addplot[%s, mark=%s, mark size=1.2pt, line width=0.9pt] coordinates {%s};%s" % (c, m, series(n, key), (r" \addlegendentry{%s}" % lab) if legend else "")
            for n, lab, c, m in GRAINS)
        band = "\\fill[ilmgrey!22] (rel axis cs:0,0) rectangle ({rel axis cs:1,0}|-{axis cs:1,%g});\n" % FLOOR
        return "\\nextgroupplot[title={%s}, ylabel={bits per sign}]\n%s%s" % (title, band, plots)

    (fig / "fig_interactions_dev.tex").write_text(r"""\definecolor{vizblue}{HTML}{257DE0}\definecolor{vizorange}{HTML}{F47230}\definecolor{vizaqua}{HTML}{00B894}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=18mm}, width=0.44\linewidth, height=56mm, xmode=log, ymode=log, log basis x=2,
  xmin=0.8, xmax=64, ymin=0.0005, ymax=2.5, xtick={1,2,4,8,16,32}, xticklabels={1,2,4,8,16,32}, ytick={0.001,0.01,0.1,1}, yticklabels={,0.01,0.1,1},
  extra y ticks={0.0007}, extra y tick labels={$<$0.001}, extra y tick style={grid=none},
  xlabel={signs back to the nearer of the two}, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, title style={font=\sffamily\scriptsize\bfseries, yshift=-3pt},
  axis x line*=bottom, axis y line*=left, ymajorgrids, grid style={ilmgrey!25}, legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.98,0.98)}, anchor=north east, legend cell align=left}]
%s
%s
\end{groupplot}
\end{tikzpicture}
""" % (panel("told_by_both", "a What the two signs say together", True), panel("needs_both", "b The part a sum cannot say", False)))

    rows = []
    for n, lab, _, _ in GRAINS:
        for key, what in (("told_by_both", "together"), ("needs_both", "needs both")):
            cells = " & ".join(("%.3f" % D[n]["by"][p][key]).replace("-0.000", "0.000") for p in SHOWN[:9])
            rows.append((lab if key == "told_by_both" else "") + " & " + what + " & " + cells + r" \\")
        rows.append(r"\addlinespace")
    (HERE.parent / "figures/interactions_table.tex").write_text(
        "% generated by nature/make_interactions_figure.py from references/evidence/interactions_by_distance; do not edit\n"
        r"\begin{tabular}{@{}llrrrrrrrrr@{}}\toprule" + "\n"
        r"signs and their kinds & bits a sign & " + " & ".join("%d,%d" % p for p in SHOWN[:9]) + r" \\\midrule" + "\n" + "\n".join(rows[:-1]) + "\n" + r"\bottomrule\end{tabular}" + "\n")

    if num:
        for n, tag in (("english", "En"), ("tokens", "Tok"), ("topics", "Top"), ("slot_topic", "Slot")):
            if n not in D:
                continue
            by = D[n]["by"]
            num(f"Int{tag}Near", by[(1, 2)]["needs_both"], "{:.2f}")
            num(f"Int{tag}NearAll", by[(1, 2)]["told_by_both"], "{:.2f}")
            num(f"Int{tag}NearShare", 100 * by[(1, 2)]["needs_both"] / by[(1, 2)]["told_by_both"], "{:.0f}")
            num(f"Int{tag}Far", max(by[(16, 24)]["needs_both"], 0.0), "{:.3f}")
            num(f"Int{tag}FarAll", by[(16, 24)]["told_by_both"], "{:.3f}")
            num(f"Int{tag}LastFar", by[(1, 16)]["needs_both"], "{:.3f}")
            num(f"Int{tag}LastFarAll", by[(1, 16)]["told_by_both"], "{:.2f}")
            if D[n].get("spectrum"):
                s = D[n]["spectrum"]
                num(f"Int{tag}OneNinety", s["one_sign"]["numbers_for_90_percent"], "{:d}")
                num(f"Int{tag}TwoHalf", s["two_signs"]["numbers_for_half"], "{:d}")
                num(f"Int{tag}TwoNinety", s["two_signs"]["numbers_for_90_percent"], "{:d}")
        k = D["tokens"]["kinds"]
        num("IntKinds", k if isinstance(k, int) else k[0], "{:d}")
    registered(num)
    far_row(num)
    return True


if __name__ == "__main__":
    print(write())
