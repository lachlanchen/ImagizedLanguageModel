"""Figures and table of what past signs say about the next one, by how far back they stand.

The article's figure (figures/fig_interactions.tex, three panels) is drawn from the registered measurement E81
(references/evidence/e81_interactions_finer_grain: pairs at 62, 236 and 247 kinds, three signs at 32 kinds, and the
calibration E81c). The development measurement that preceded it (references/evidence/interactions_by_distance, the frozen
files of scripts/measure_interactions_by_distance.py) is drawn as it was for the supplement
(figures/fig_interactions_dev.tex) and gives ../figures/interactions_table.tex for the long paper. Returns the numbers
the texts quote. Called by make_figures.py; can be run alone.
"""

import json
import math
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
E85 = HERE.parents[2] / "references/evidence/e85_shuffled_far_context"
BYTARGET = HERE.parents[2] / "references/evidence/learner_against_network_by_target/e85_targets_e74_learner.json"


def shuffle_panel(num=None):
    """What a released network keeps of what far context is worth to it when the far context is reordered (E85):
    bars for its own text and for text it never read. Returns the axis, or None when the test has no result."""
    if not (E85 / "result.json").exists():
        return None
    R = json.loads((E85 / "result.json").read_text())
    own, wiki = R["texts"]["own"], R["texts"]["wikipedia"]
    rows = [("P16 four orders averaged", "pieces of eight, random order"), ("S16 four orders averaged", "single tokens, random order"),
            ("S64 one order", "tokens beyond 64 in random order"), ("N64", "no tokens beyond 64"), ("R16", "far part of another passage")]
    bars = lambda t: " ".join("(%.1f,%d)" % (100 * t["share_kept"][k]["share"], i) for i, (k, _) in enumerate(rows))
    axis = r"""\begin{axis}[name=shuffle, at={(order.outer north east)}, anchor=outer north west, xshift=3mm, width=0.50\linewidth, height=50mm, xbar, bar width=3.3pt,
  xmin=-45, xmax=122, xtick={0,25,50,75,100}, xticklabels={0,25,50,75,100}, ytick={0,1,2,3,4}, yticklabels={%s}, y dir=reverse, enlarge y limits=0.16,
  xlabel={share kept of what far context is worth to the network (\%%)}, title={e A network's far context, reordered},
  tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, title style={font=\sffamily\scriptsize\bfseries, yshift=-3pt},
  axis x line*=bottom, axis y line*=left, xmajorgrids, grid style={ilmgrey!25}, y tick style={draw=none},
  nodes near coords={\pgfmathprintnumber[fixed, precision=0, assume math mode=true]{\pgfplotspointmeta}}, nodes near coords style={font=\sffamily\tiny, text=black, inner sep=1.2pt},
  legend style={font=\sffamily\tiny, draw=none, fill=none, at={(1.0,0.02)}, anchor=south east, legend cell align=left}, area legend, reverse legend,
  legend image code/.code={\draw[#1, draw=none] (0cm,-0.07cm) rectangle (0.28cm,0.07cm);}]
\draw[ilmgrey!150, line width=0.5pt] (axis cs:0,-0.6) -- (axis cs:0,4.6);
\addplot[fill=ilmgrey!75, draw=none] coordinates {%s}; \addlegendentry{text new to it}
\addplot[fill=vizblue, draw=none] coordinates {%s}; \addlegendentry{its own text}
\end{axis}""" % (",".join("{%s}" % lab for _, lab in rows), bars(wiki), bars(own))
    if num:
        pc = lambda v: 100 * v
        num("ShufCases", own["cases"], "{:d}")
        num("ShufCasesWiki", wiki["cases"], "{:d}")
        num("ShufWorth", own["above_A"]["N16"]["mean"], "{:.2f}")
        num("ShufWorthLo", own["above_A"]["N16"]["low"], "{:.2f}")
        num("ShufWorthHi", own["above_A"]["N16"]["high"], "{:.2f}")
        num("ShufWorthWiki", wiki["above_A"]["N16"]["mean"], "{:.2f}")
        for tag, key in (("Pieces", "P16 four orders averaged"), ("PiecesOne", "P16 one order"), ("Tokens", "S16 four orders averaged"), ("TokensOne", "S16 one order"), ("Sixty", "N64"), ("BeyondSixty", "S64 one order")):
            for t, suffix in ((own, ""), (wiki, "Wiki")):
                num(f"Shuf{tag}{suffix}", pc(t["share_kept"][key]["share"]), "{:.0f}")
                num(f"Shuf{tag}{suffix}Lo", pc(t["share_kept"][key]["low"]), "{:.0f}")
                num(f"Shuf{tag}{suffix}Hi", pc(t["share_kept"][key]["high"]), "{:.0f}")
        num("ShufBeyondBits", own["above_A"]["S64 one order"]["mean"], "{:.2f}")
        num("ShufNoBeyondBits", own["above_A"]["N64"]["mean"], "{:.2f}")
        num("ShufOtherCosts", own["bits_per_token"]["R16"]["mean"] - own["bits_per_token"]["N16"]["mean"], "{:.2f}")
        num("ShufOtherWiki", pc(wiki["share_kept"]["R16"]["share"]), "{:.0f}")
        base = wiki["bits_per_token"]["R16"]["mean"] - wiki["bits_per_token"]["A"]["mean"]  # on text new to the network, measured from the control
        num("ShufPiecesWikiControl", pc((wiki["bits_per_token"]["R16"]["mean"] - wiki["bits_per_token"]["P16 four orders averaged"]["mean"]) / base), "{:.0f}")
        num("ShufTokensWikiControl", pc((wiki["bits_per_token"]["R16"]["mean"] - wiki["bits_per_token"]["S16 four orders averaged"]["mean"]) / base), "{:.0f}")
        num("ShufPieceBelowToken", own["piece_below_token"]["mean"], "{:.2f}")
        num("ShufNearBits", own["first_target"]["X_above_A"]["mean"], "{:.1f}")
        num("ShufFarBits", own["first_target"]["S16_above_A"]["mean"], "{:.1f}")
        num("ShufNearRatio", own["first_target"]["X_over_S16"]["ratio"], "{:.1f}")
        num("ShufA", own["bits_per_token"]["A"]["mean"], "{:.2f}")
        num("ShufNSixteen", own["bits_per_token"]["N16"]["mean"], "{:.2f}")
        num("ShufPiecesBitsAvg", own["bits_per_token"]["P16 four orders averaged"]["mean"], "{:.2f}")
        num("ShufTokensBitsAvg", own["bits_per_token"]["S16 four orders averaged"]["mean"], "{:.2f}")
        num("ShufHeld", R["predictions_held"], "{:d}")
        num("ShufPredictions", len(R["predictions"]), "{:d}")
        if BYTARGET.exists():  # development beside the test: the counting learner on the same targets
            B = json.loads(BYTARGET.read_text())
            num("ShufLearner", B["all"]["learner"], "{:.2f}")
            num("ShufLearnerShare", pc(B["share_of_far_context_worth_the_learner_recovers"]), "{:.0f}")
            c = B["classes"]
            num("ShufGapNoPair", pc(c[0]["share_of_the_gap"] + c[1]["share_of_the_gap"]), "{:.0f}")
            num("ShufNoPairTargets", pc(c[0]["share_of_targets"] + c[1]["share_of_targets"]), "{:.0f}")
            for tag, r in (("New", c[0]), ("Seen", c[1]), ("Pair", c[2]), ("Triple", c[3])):
                num(f"ShufLearner{tag}", r["bits"]["learner"], "{:.2f}")
                num(f"ShufNet{tag}", r["bits"]["A"], "{:.2f}")
                num(f"ShufNetNear{tag}", r["bits"]["N16"], "{:.2f}")
                num(f"ShufNetPieces{tag}", r["bits"]["P16_four"], "{:.2f}")
                num(f"ShufNetTokens{tag}", r["bits"]["S16_four"], "{:.2f}")
                num(f"ShufShare{tag}", pc(r["share_of_targets"]), "{:.0f}")
    return axis


E87 = HERE.parents[2] / "references/evidence/e87_grain_of_order"
E88 = HERE.parents[2] / "references/evidence/e88_words_as_the_unit"


def words_marks(num=None):
    """E88 inside E87's panel: units cut at the boundaries of words, and of clauses, kept whole in random order
    (filled diamonds), against units of the same lengths cut elsewhere (open diamonds), at the mean length of the
    units. Returns the plot commands, or nothing when the test has no result."""
    if not (E88 / "result.json").exists():
        return ""
    R = json.loads((E88 / "result.json").read_text())
    own, wiki = R["texts"]["own"], R["texts"]["wikipedia"]
    out = []
    for fam, ctl in (("W", "WR"), ("C", "CR")):
        x = math.log2(own["units"][fam]["mean_tokens"])
        for k, mark, fill in ((ctl, "diamond", "white"), (fam, "diamond*", "vizgreen")):
            q = own["share_kept"][k]
            out.append(r"\addplot[only marks, mark=%s, mark size=2.1pt, vizgreen, mark options={fill=%s, line width=0.6pt}, forget plot, error bars/.cd, y dir=both, y explicit, error bar style={line width=0.4pt}] coordinates {(%.3f,%.1f) += (0,%.1f) -= (0,%.1f)};"
                       % (mark, fill, x, 100 * q["share"], 100 * (q["high"] - q["share"]), 100 * (q["share"] - q["low"])))
    w, c = own["share_kept"]["W"], own["share_kept"]["C"]
    xw, xc = math.log2(own["units"]["W"]["mean_tokens"]), math.log2(own["units"]["C"]["mean_tokens"])
    out.append(r"\node[font=\sffamily\tiny, vizgreen!70!black, anchor=south east, inner sep=1.5pt] at (axis cs:%.3f,%.1f) {words};" % (xw - 0.08, 100 * w["share"]))
    out.append(r"\node[font=\sffamily\tiny, vizgreen!70!black, anchor=south, inner sep=2.5pt] at (axis cs:%.3f,%.1f) {clauses};" % (xc, 100 * c["share"]))
    if num:
        pc = lambda v: 100 * v
        for t, suffix in ((own, ""), (wiki, "Wiki")):
            for k, tag in (("W", "Words"), ("WR", "WordsElsewhere"), ("C", "Clauses"), ("CR", "ClausesElsewhere")):
                q = t["share_kept"][k]
                num(f"Unit{tag}{suffix}", pc(q["share"]), "{:.0f}")
                num(f"Unit{tag}{suffix}Lo", pc(q["low"]), "{:.0f}")
                num(f"Unit{tag}{suffix}Hi", pc(q["high"]), "{:.0f}")
                num(f"Unit{tag}{suffix}Control", pc(t["share_kept_from_the_control"][k]["share"]), "{:.0f}")
                num(f"Unit{tag}{suffix}One", pc(t["share_kept_one_order"][k]["share"]), "{:.0f}")
            for fam, tag in (("W", "Words"), ("C", "Clauses")):
                num(f"Unit{tag}{suffix}Length", t["units"][fam]["mean_tokens"], "{:.1f}")
                num(f"Unit{tag}{suffix}OnCurve", pc(t["fixed_runs_at_the_mean_length"][fam]), "{:.0f}")
            d = t["words_below_other_cuts_bits"]
            num(f"UnitWordsGain{suffix}", d["mean"], "{:.2f}")
            num(f"UnitWordsGain{suffix}Lo", d["low"], "{:.2f}")
            num(f"UnitWordsGain{suffix}Hi", d["high"], "{:.2f}")
            d = t["clauses_below_other_cuts_bits"]
            num(f"UnitClausesGain{suffix}", d["mean"], "{:.2f}")
            num(f"UnitClausesGain{suffix}Lo", d["low"], "{:.2f}")
            num(f"UnitClausesGain{suffix}Hi", d["high"], "{:.2f}")
        num("UnitSingleTokens", pc(own["units"]["W"]["share_of_single_tokens"]), "{:.0f}")
        num("UnitHeld", R["predictions_held"], "{:d}")
        num("UnitPredictions", len(R["predictions"]), "{:d}")
    return "\n".join(out)


def grain_panel(num=None):
    """At what grain a past turns from a sequence into a bag (E87): the share a released network keeps of what far
    context is worth to it, against the length of the runs the far part is cut into, with the runs whole and in random
    order, and with the runs in place and shuffled inside. Returns the axis, or None when the test has no result."""
    if not (E87 / "result.json").exists():
        return None
    R = json.loads((E87 / "result.json").read_text())
    own, wiki, Ls = R["texts"]["own"], R["texts"]["wikipedia"], R["lengths"]
    last = len(Ls) + 1

    def curve(t, family, bars):
        sh = t["share_kept"]
        keys = ["S"] + [f"P{L}" for L in Ls] + [None] if family == "P" else [None] + [f"I{L}" for L in Ls] + ["S"]
        out = []
        for x, k in enumerate(keys):
            if k is None:
                out.append("(%d,100)" % x)
            elif bars:
                out.append("(%d,%.1f) += (0,%.1f) -= (0,%.1f)" % (x, 100 * sh[k]["share"], 100 * (sh[k]["high"] - sh[k]["share"]), 100 * (sh[k]["share"] - sh[k]["low"])))
            else:
                out.append("(%d,%.1f)" % (x, 100 * sh[k]["share"]))
        return " ".join(out)

    axis = r"""\begin{axis}[name=shuffle, at={(order.outer north east)}, anchor=outer north west, xshift=3mm, width=0.50\linewidth, height=50mm,
  xmin=-0.35, xmax=%d.35, ymin=0, ymax=108, xtick={0,...,%d}, xticklabels={1,%s,all}, ytick={0,25,50,75,100},
  xlabel={tokens in a run of the far context}, ylabel={share kept of its worth (\%%)}, title={e A network's far context, reordered},
  tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, title style={font=\sffamily\scriptsize\bfseries, yshift=-3pt},
  axis x line*=bottom, axis y line*=left, ymajorgrids, grid style={ilmgrey!25},
  legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.5,0.0)}, anchor=south, legend cell align=left, row sep=-2pt}]
\addplot[vizblue!55, dashed, line width=0.6pt, mark=o, mark size=1.0pt, mark options={solid}, forget plot] coordinates {%s};
\addplot[vizorange!60, dashed, line width=0.6pt, mark=square, mark size=1.0pt, mark options={solid}, forget plot] coordinates {%s};
\addplot[vizblue, line width=0.9pt, mark=*, mark size=1.3pt, error bars/.cd, y dir=both, y explicit, error bar style={line width=0.4pt}] coordinates {%s};
\addlegendentry{runs whole, their order random}
\addplot[vizorange, line width=0.9pt, mark=square*, mark size=1.2pt, error bars/.cd, y dir=both, y explicit, error bar style={line width=0.4pt}] coordinates {%s};
\addlegendentry{runs in place, the order inside random}
\addlegendimage{ilmgrey!150, dashed, line width=0.6pt} \addlegendentry{dashed: text new to the network}
%s
\end{axis}""" % (last, last, ",".join(str(L) for L in Ls), curve(wiki, "P", False), curve(wiki, "I", False), curve(own, "P", True), curve(own, "I", True), words_marks(num))
    if num:
        pc = lambda v: 100 * v
        for L in Ls:
            for fam, tag in (("P", "Whole"), ("I", "Inside")):
                word = {2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "ThirtyTwo"}[L]
                for t, suffix in ((own, ""), (wiki, "Wiki")):
                    q = t["share_kept"][f"{fam}{L}"]
                    num(f"Grain{tag}{word}{suffix}", pc(q["share"]), "{:.0f}")
                    num(f"Grain{tag}{word}{suffix}Lo", pc(q["low"]), "{:.0f}")
                    num(f"Grain{tag}{word}{suffix}Hi", pc(q["high"]), "{:.0f}")
                num(f"Grain{tag}{word}Control", pc(wiki["share_kept_from_the_control"][f"{fam}{L}"]["share"]), "{:.0f}")
            one = own["share_kept_one_order"]
            num(f"GrainWhole{word}One", pc(one[f"P{L}"]["share"]), "{:.0f}")
            num(f"GrainInside{word}One", pc(one[f"I{L}"]["share"]), "{:.0f}")
        num("GrainPlaceAdds", pc(own["share_kept"][f"I{Ls[-1]}"]["share"] - own["share_kept"]["S"]["share"]), "{:.0f}")
        num("GrainPlaceAddsWiki", pc(wiki["share_kept"][f"I{Ls[-1]}"]["share"] - wiki["share_kept"]["S"]["share"]), "{:.0f}")
        num("GrainReproduced", max(own["reproduced"]["largest_difference_bits"], wiki["reproduced"]["largest_difference_bits"]), "{:.5f}")
        num("GrainHeld", R["predictions_held"], "{:d}")
        num("GrainPredictions", len(R["predictions"]), "{:d}")
        d = R["decision"]
        if d["shortest_length_at_which_whole_runs_keep_0p6"]:
            num("GrainShortest", d["shortest_length_at_which_whole_runs_keep_0p6"], "{:d}")
        if d["whole_runs_first_ahead_of_shuffled_runs_at"]:
            num("GrainCrossing", d["whole_runs_first_ahead_of_shuffled_runs_at"], "{:d}")
    return axis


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
    shuffled, grain = shuffle_panel(num), grain_panel(num)  # E85's bars give way to E87's curves once they exist
    if grain or shuffled:
        panels.append(grain or shuffled)
    (HERE / "figures/fig_interactions_far.tex").write_text(
        "\\definecolor{vizblue}{HTML}{257DE0}\\definecolor{vizorange}{HTML}{F47230}\\definecolor{vizaqua}{HTML}{00B894}\\definecolor{vizgreen}{HTML}{2E9E4F}\n\\begin{tikzpicture}\n"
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


def window_numbers(num=None):
    """E82: what a linear, a squares, a quadratic and a network reading of the count image of a whole far window tell.
    Numbers for the text and the supplement's table (figures/window_table.tex). Nothing when the test has no result."""
    if not (E82 / "result.json").exists():
        return False
    R = json.loads((E82 / "result.json").read_text())
    W = R["windows"]
    names = list(W)
    rows = []
    for n in names:
        w = W[n]
        net = ("%+.3f" % w["network_adds"]["bits"]).replace("-", "$-$") if "network_adds" in w else "--"
        rows.append("%s & %d %s %d & %.3f & %s & %s & %s & %s & %s \\\\" % (
            n, w["window"][0], "and" if n == "2" else "to", w["window"][-1], w["linear_tells"]["bits"],
            ("%+.3f" % w["squares_add"]["bits"]).replace("-", "$-$"), ("%+.3f" % w["unlike_products_add"]["bits"]).replace("-", "$-$"),
            ("%+.3f" % w["quadratic_adds"]["bits"]).replace("-", "$-$"), ("%+.1f" % (100 * w["quadratic_share"])).replace("-", "$-$"), net))
    (HERE / "figures/window_table.tex").write_text(
        "% generated by make_interactions_figure.py from references/evidence/e82_far_window_readings; do not edit\n"
        r"\begin{tabular}{@{}rlrrrrrr@{}}\toprule" + "\n"
        r"signs & places back & a sum tells & squares add & unlike products add & both add & as a share (\%) & a network adds \\\midrule" + "\n"
        + "\n".join(rows) + "\n" + r"\bottomrule\end{tabular}" + "\n")
    if num:
        words = {"2": "Two", "4": "Four", "8": "Eight", "16": "Sixteen", "32": "ThirtyTwo", "49": "All"}
        for n in names:
            w, tag = W[n], words[n]
            num(f"Window{tag}Linear", w["linear_tells"]["bits"], "{:.2f}")
            num(f"Window{tag}Quadratic", w["quadratic_adds"]["bits"], "{:.3f}")
            num(f"Window{tag}Share", 100 * w["quadratic_share"], "{:.1f}")
            num(f"Window{tag}ShareAbs", abs(100 * w["quadratic_share"]), "{:.1f}")
            num(f"Window{tag}Squares", w["squares_add"]["bits"], "{:.3f}")
            num(f"Window{tag}Unlike", w["unlike_products_add"]["bits"], "{:.3f}")
            if "network_adds" in w:
                num(f"Window{tag}Network", w["network_adds"]["bits"], "{:.3f}")
                num(f"Window{tag}NetworkAbs", abs(w["network_adds"]["bits"]), "{:.3f}")
                num(f"Window{tag}NetworkShare", 100 * w["network_share"], "{:.1f}")
        best = max(names, key=lambda n: W[n]["quadratic_share"])
        num("WindowBestSigns", int(best), "{:d}")
        num("WindowBestShare", 100 * W[best]["quadratic_share"], "{:.1f}")
        num("WindowKinds", W[names[0]]["kinds"], "{:d}")
        num("WindowHeld", sum(bool(v) for v in R["predictions"].values()), "{:d}")
        num("WindowPredictions", len(R["predictions"]), "{:d}")
        num("WindowBuilt", int(bool(R["decisions"]["the_learner_is_given_a_quadratic_reading"])), "{:d}")
        num("WindowCheckFirst", 100 * json.loads((E82 / "check_first.json").read_text()).get("recovered", 0), "{:.0f}") if (E82 / "check_first.json").exists() else None
        num("WindowCheck", 100 * R["check"].get("recovered", 0), "{:.0f}")
        num("WindowSteps", R["steps"], "{:,d}")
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
    window_numbers(num)
    return True


if __name__ == "__main__":
    print(write())
