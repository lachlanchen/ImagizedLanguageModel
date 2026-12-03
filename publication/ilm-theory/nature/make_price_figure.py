"""What a counted view pays for its contexts (IlmTheory/Price.lean), measured: the loss of single views of the history
as counted, the least any fixed rates of that view give in hindsight, and their difference, at several sizes of text.
Numbers for the text, the supplement's figure and the long paper's table, from
references/evidence/price_of_views/result.json (scripts/measure_price_of_views.py). Nothing is written when it is absent.
With chain.json (scripts/measure_price_of_chain.py; IlmTheory/Parent.lean) the figure has a second row: the same views
when each count starts from what the shorter view says, by how much was read and by the strength of that start."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parents[2] / "references/evidence/price_of_views"

VIEWS = [("one", "the last sign", "one"), ("one_and_3_bits", "and 3 bits of the one before", "one + 3 bits"), ("one_and_6_bits", "and 6 bits of it", "one + 6 bits"), ("two", "the last two signs", "two"),
         ("two_and_3_bits", "and 3 bits of the third", "two + 3 bits"), ("two_and_6_bits", "and 6 bits of it", "two + 6 bits"), ("three", "the last three signs", "three")]
# one hue from light to dark as the view grows finer; the two parts of a loss in grey and orange
COLOURS = "\\definecolor{priceA}{HTML}{8DBAF0}\\definecolor{priceB}{HTML}{5B9BE8}\\definecolor{priceC}{HTML}{257DE0}\\definecolor{priceD}{HTML}{1A5AA8}\\definecolor{priceE}{HTML}{0F3566}\\definecolor{pricePaid}{HTML}{F47230}\n"
LINES = [("one", "priceA", "*"), ("one_and_3_bits", "priceB", "square*"), ("two", "priceC", "triangle*"), ("two_and_3_bits", "priceD", "diamond*"), ("three", "priceE", "pentagon*")]
AXIS = (r"tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, title style={font=\sffamily\scriptsize\bfseries, yshift=-3pt, at={(0,1)}, anchor=south west}, "
        r"axis x line*=bottom, axis y line*=left")
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def write(num=None):
    f = EV / "result.json"
    if not f.exists():
        return False
    rows = json.loads(f.read_text())["rows"]
    R = {(r["view"], r["log2_tokens"]): r for r in rows}
    sizes = sorted({r["log2_tokens"] for r in rows if all((v, r["log2_tokens"]) in R for v, _, _ in VIEWS)})
    top = sizes[-1]
    short = dict((v, s) for v, _, s in VIEWS)

    # a: the loss as counted, by how much text was read
    lo = min(R[(v, s)]["counted"] for v, _, _ in LINES for s in sizes)
    hi = max(R[(v, s)]["counted"] for v, _, _ in LINES for s in sizes)
    order = sorted(LINES, key=lambda L: -R[(L[0], top)]["counted"])  # labels at the right end, pushed apart where two lines end together
    ys, last = {}, None
    for v, _, _ in reversed(order):
        y = R[(v, top)]["counted"]
        y = y if last is None else max(y, last + 0.21)
        ys[v], last = y, y
    plots = "\n".join("\\addplot[%s, line width=0.9pt, mark=%s, mark size=1.3pt] coordinates {%s};\n\\node[anchor=west, font=\\sffamily\\tiny, text=black] at (axis cs:%.2f,%.3f) {%s};"
                      % (c, m, " ".join("(%d,%.4f)" % (s, R[(v, s)]["counted"]) for s in sizes), top + 0.15, ys[v], short[v]) for v, c, m in LINES)
    a = r"""\begin{axis}[name=loss, width=0.47\linewidth, height=56mm, xmin=%.1f, xmax=%.1f, ymin=%.1f, ymax=%.1f, xtick={%s}, xticklabels={%s},
  xlabel={tokens read}, ylabel={bits per token, as counted}, title={a\enspace One view alone, by how much it has read},
  %s, ymajorgrids, grid style={ilmgrey!25}, clip=false]
%s
\end{axis}""" % (sizes[0] - 0.4, top + 0.4, int(lo * 2) / 2, int(hi * 2 + 1) / 2, ",".join(str(s) for s in sizes), ",".join("$2^{%d}$" % s for s in sizes), AXIS, plots)

    # b: at the largest size, the two parts of every view's loss
    n = len(VIEWS)
    hind = " ".join("(%.4f,%d)" % (R[(v, top)]["hindsight"], n - 1 - i) for i, (v, _, _) in enumerate(VIEWS))
    price = " ".join("(%.4f,%d)" % (R[(v, top)]["price"], n - 1 - i) for i, (v, _, _) in enumerate(VIEWS))
    total = "\n".join("\\node[anchor=west, font=\\sffamily\\tiny, text=black] at (axis cs:%.3f,%d) {%.2f};" % (R[(v, top)]["counted"] + 0.08, n - 1 - i, R[(v, top)]["counted"]) for i, (v, _, _) in enumerate(VIEWS))
    b = r"""\begin{axis}[name=parts, at={(loss.outer north east)}, anchor=outer north west, xshift=16mm, width=0.40\linewidth, height=56mm, xbar stacked, bar width=6pt, xmin=0, xmax=%.1f,
  ytick={%s}, yticklabels={%s}, ymin=-0.6, ymax=%.1f, xlabel={bits per token after $2^{%d}$ tokens}, title={b\enspace What the loss is made of},
  legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.5,-0.27)}, anchor=north, legend columns=2, /tikz/every even column/.append style={column sep=6pt}}, legend cell align=left, area legend,
  %s, xmajorgrids, grid style={ilmgrey!25}, clip=false]
\addplot[fill=ilmgrey!60, draw=white, line width=0.6pt] coordinates {%s};
\addlegendentry{the best fixed rates, in hindsight}
\addplot[fill=pricePaid, draw=white, line width=0.6pt] coordinates {%s};
\addlegendentry{the price of counting}
%s
\end{axis}""" % (max(R[(v, top)]["counted"] for v, _, _ in VIEWS) + 1.0, ",".join(str(i) for i in range(n)), ",".join("{" + s + "}" for _, _, s in reversed(VIEWS)), n - 0.4, top, AXIS, hind, price, total)

    cd, chained = chain_panels(R, sizes)
    (HERE / "figures/fig_price.tex").write_text("% generated by make_price_figure.py from references/evidence/price_of_views; do not edit\n" + COLOURS + "\\begin{tikzpicture}\n" + a + "\n" + b + "\n" + cd + "\\end{tikzpicture}\n")

    # the long paper's table: the loss as counted at every size (the best view of a size in bold), and the parts at the largest
    best = {s: min(VIEWS, key=lambda V: R[(V[0], s)]["counted"])[0] for s in sizes}
    body = []
    for v, _, s_ in VIEWS:
        r = R[(v, top)]
        cells = " & ".join(("\\textbf{%.3f}" if best[s] == v else "%.3f") % R[(v, s)]["counted"] for s in sizes)
        body.append("%s & %s & %.3f & %.3f & %.3f & %.1f \\\\" % (s_, cells, r["hindsight"], r["price"], r["bound_by_cells"], r["cells"] / 1e6))
    (HERE.parent / "figures/price_table.tex").write_text(
        "% generated by nature/make_price_figure.py from references/evidence/price_of_views; do not edit\n"
        "\\begin{tabular}{@{}l" + "r" * len(sizes) + "rrrr@{}}\\toprule\n"
        " & \\multicolumn{%d}{c}{as counted, after this many tokens} & \\multicolumn{4}{c}{after $2^{%d}$ tokens} \\\\\\cmidrule(lr){2-%d}\\cmidrule(l){%d-%d}\n" % (len(sizes), top, len(sizes) + 1, len(sizes) + 2, len(sizes) + 5)
        + "view & " + " & ".join("$2^{%d}$" % s for s in sizes) + " & hindsight & price & bound & cells, $10^6$ \\\\\\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\n")

    if num:
        num("PriceTop", top, "{:d}")
        num("PriceSizes", WORDS.get(len(sizes), str(len(sizes))))
        for v, tag in (("one", "One"), ("one_and_3_bits", "OneThree"), ("one_and_6_bits", "OneSix"), ("two", "Two"), ("two_and_3_bits", "TwoThree"), ("two_and_6_bits", "TwoSix"), ("three", "Three")):
            r = R[(v, top)]
            num(f"Price{tag}", r["counted"], "{:.2f}")
            num(f"Price{tag}Hind", r["hindsight"], "{:.2f}")
            num(f"Price{tag}Paid", r["price"], "{:.2f}")
            num(f"Price{tag}First", R[(v, sizes[0])]["counted"], "{:.2f}")
        num("PriceFirstSize", sizes[0], "{:d}")
        num("PriceThreeShare", 100 * R[("three", top)]["price"] / R[("three", top)]["counted"], "{:.0f}")
        num("PriceBestFirst", short[best[sizes[0]]])
        num("PriceBestTop", short[best[top]])
        changes = [s for i, s in enumerate(sizes) if i and best[s] != best[sizes[i - 1]]]
        if changes:
            num("PriceChangeAt", changes[0], "{:d}")
            num("PriceBestAtChange", short[best[changes[0]]])
        blind = [(v, v.replace("_bits", "_random_bits")) for v in ("one_and_3_bits", "one_and_6_bits", "two_and_3_bits", "two_and_6_bits")]
        if all((b_, top) in R for _, b_ in blind):  # the same bits cut from vectors that say nothing about the signs
            d = [R[(b_, top)]["counted"] - R[(v, top)]["counted"] for v, b_ in blind]
            num("PriceBlindLeast", min(d), "{:.3f}")
            num("PriceBlindMost", max(d), "{:.3f}")
            num("PriceBlindOneThree", R[("one_and_3_random_bits", top)]["counted"], "{:.2f}")
            num("PriceBlindOneThreeMore", d[0], "{:.3f}")
            num("PriceBlindOneThreeHind", R[("one_and_3_random_bits", top)]["hindsight"], "{:.2f}")
        if chained:
            C, cs, strengths = chained
            ct = cs[-1]
            # the long paper's table: each view alone and at the end of a chain, at every size; and the chains by strength at the largest
            rows = ["%s & %s & %s \\\\" % (name, " & ".join("%.3f" % C[size]["alone_laplace"][v] for size in cs), " & ".join("%.3f" % C[size]["chain"]["2.0"][v] for size in cs))
                    for v, name in (("one", "the last sign"), ("two", "the last two"), ("three", "the last three"))]
            by = ["%s & %s \\\\" % ("$%s$" % {0.125: "1/8", 0.25: "1/4", 0.5: "1/2"}.get(k, "%g" % k), " & ".join(("\\textbf{%.3f}" if k == min(strengths, key=lambda q: C[ct]["chain"][str(float(q))][v]) else "%.3f")
                                                                                                    % C[ct]["chain"][str(float(k))][v] for v in ("one", "two", "three"))) for k in strengths]
            (HERE.parent / "figures/chain_table.tex").write_text(
                "% generated by nature/make_price_figure.py from references/evidence/price_of_views/chain.json; do not edit\n"
                "\\begin{tabular}{@{}l" + "r" * (2 * len(cs)) + "@{}}\\toprule\n"
                " & \\multicolumn{%d}{c}{alone, by Laplace's rule} & \\multicolumn{%d}{c}{at the end of a chain, $s=2$} \\\\\\cmidrule(lr){2-%d}\\cmidrule(l){%d-%d}\n" % (len(cs), len(cs), len(cs) + 1, len(cs) + 2, 2 * len(cs) + 1)
                + "view & " + " & ".join(["$2^{%d}$" % size for size in cs] * 2) + " \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n\n\\medskip\n"
                "\\begin{tabular}{@{}lrrr@{}}\\toprule\n strength $s$ & \\multicolumn{3}{c}{the chain after $2^{%d}$ tokens, ending at} \\\\\\cmidrule(l){2-4}\n & the last sign & the last two & the last three \\\\\\midrule\n" % ct
                + "\n".join(by) + "\n\\bottomrule\\end{tabular}\n")
            at = lambda s_, v, size=ct: C[size]["chain"][str(float(s_))][v]
            num("ChainTop", ct, "{:d}")
            num("ChainFirstSize", cs[0], "{:d}")
            for v, tag in (("one", "One"), ("two", "Two"), ("three", "Three")):
                num(f"Chain{tag}", at(2, v), "{:.2f}")
                num(f"Chain{tag}Alone", C[ct]["alone_laplace"][v], "{:.2f}")
                num(f"Chain{tag}First", at(2, v, cs[0]), "{:.2f}")
                k = min(strengths, key=lambda s_: at(s_, v))
                num(f"Chain{tag}BestStrength", STRENGTH_WORDS.get(k, "%g" % k))
                num(f"Chain{tag}Best", at(k, v), "{:.2f}")
                num(f"Chain{tag}Weak", at(min(strengths), v), "{:.2f}")
                num(f"Chain{tag}Strong", at(max(strengths), v), "{:.2f}")
            if (("one", ct) in R):  # the best single view of the first measurement at the same size
                bv = min(VIEWS, key=lambda V: R[(V[0], ct)]["counted"])
                num("ChainAloneBest", R[(bv[0], ct)]["counted"], "{:.2f}")
                num("ChainAloneBestName", bv[2])
                num("ChainGain", R[(bv[0], ct)]["counted"] - at(2, "three"), "{:.2f}")
            if all(at(2, "three", size) < at(2, "two", size) < at(2, "one", size) for size in cs):  # defined only when it is so
                num("ChainFinestBest", "yes")
            num("ChainWeakest", STRENGTH_WORDS.get(min(strengths), "%g" % min(strengths)))
            num("ChainStrongest", STRENGTH_WORDS.get(max(strengths), "%g" % max(strengths)))
        first_occurrences(num)
    return True


def first_occurrences(num):
    """What a shorter view should count (IlmTheory/FirstMet.lean): the chain with exact cells counted both ways
    (scripts/dev_chain_first_occurrences.py), and the learner with that one change (scripts/dev_first_occurrences_in_the_learner.py)."""
    f, g = EV / "first_occurrences.json", EV / "first_occurrences_learner.json"
    if not f.exists():
        return
    rows = {r["log2_tokens"]: r for r in json.loads(f.read_text())["rows"]}
    top = max(rows)
    r = rows[top]
    num("FirstTop", top, "{:d}")
    for end, tag in (("ending at the last three", "Three"), ("ending at the last two", "Two")):
        for part, ptag in (("whole", ""), ("second_half", "Late")):
            a, b = r[part][end]["all"], r[part][end]["first"]
            num(f"First{tag}All{ptag}", min(a), "{:.2f}")  # each way at its best strength
            num(f"First{tag}First{ptag}", min(b), "{:.2f}")
            num(f"First{tag}Gain{ptag}", min(a) - min(b), "{:.3f}")
    a, b = r["whole"]["ending at the last three"]["all"], r["whole"]["ending at the last three"]["first"]
    num("FirstAllBestStrength", STRENGTH_WORDS[r["strengths"][a.index(min(a))]])
    # the long paper's table: both ways of counting, by strength, over the whole text and over its second half
    cols = [(part, end, way) for part in ("whole", "second_half") for end in ("ending at the last two", "ending at the last three") for way in ("all", "first")]
    body = ["%s & %s \\\\" % ("$%s$" % {0.5: "1/2"}.get(k_, "%g" % k_), " & ".join(("\\textbf{%.3f}" if r[p_][e_][w_][i] == min(r[p_][e_][w_]) else "%.3f") % r[p_][e_][w_][i] for p_, e_, w_ in cols))
            for i, k_ in enumerate(r["strengths"])]
    (HERE.parent / "figures/first_table.tex").write_text(
        "% generated by nature/make_price_figure.py from references/evidence/price_of_views/first_occurrences.json; do not edit\n"
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\\toprule\n"
        " & \\multicolumn{4}{c}{all $2^{" + str(top) + "}$ tokens} & \\multicolumn{4}{c}{their second half} \\\\\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\n"
        " & \\multicolumn{2}{c}{chain of two} & \\multicolumn{2}{c}{chain of three} & \\multicolumn{2}{c}{chain of two} & \\multicolumn{2}{c}{chain of three} \\\\\n"
        "strength $s$ & all & first & all & first & all & first & all & first \\\\\\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\n")
    num("FirstFirstBestStrength", STRENGTH_WORDS[r["strengths"][b.index(min(b))]])
    if not g.exists():
        return
    for L in json.loads(g.read_text())["rows"]:
        tag = "FirstLearner" if L["learner"] == "plain" else "FirstField"
        num(tag + "Size", L["log2_tokens"], "{:d}")
        num(tag, -L["difference_second_half"], "{:.3f}")
        num(tag + "Error", L["standard_error"], "{:.4f}")
        num(tag + "Start", -L["difference_by_million_tokens"][0], "{:+.3f}")
        num(tag + "End", -L["difference_by_million_tokens"][-1], "{:.3f}")
        num(tag + "Bits", L["bits_second_half"], "{:.2f}")
        num(tag + "Control", L["control_second_half"], "{:.2f}")
        by = ["%.3f" % -x for x in L["difference_by_million_tokens"]]
        num(tag + "ByMillion", ", ".join(by[:-1]) + " and " + by[-1])


STRENGTH_WORDS = {0.125: "an eighth", 0.25: "a quarter", 0.5: "a half", 1.0: "one", 2.0: "two", 4.0: "four", 8.0: "eight"}
CHAIN = [("one", "priceA", "*", "one"), ("two", "priceC", "triangle*", "two"), ("three", "priceE", "pentagon*", "three")]


def apart(values, gap):
    """Heights for labels at these values, pushed apart from the lowest up so that none is nearer than gap to the one below."""
    ys, last = {}, None
    for k in sorted(values, key=values.get):
        y = values[k] if last is None else max(values[k], last + gap)
        ys[k], last = y, y
    return ys


def chain_panels(R, sizes):
    """c: the last sign, the last two, the last three alone (dashed) and in a chain with strength two (solid), by tokens read.
    d: the chains at the largest size, by the strength with which a count starts from the shorter view."""
    f = EV / "chain.json"
    if not f.exists():
        return "", None
    J = json.loads(f.read_text())
    C = {r["log2_tokens"]: r for r in J["rows"]}
    cs, strengths = sorted(C), sorted(J["strengths"])
    ct = cs[-1]
    alone = {v: [C[s]["alone_laplace"][v] for s in cs] for v, _, _, _ in CHAIN}
    led = {v: [C[s]["chain"]["2.0"][v] for s in cs] for v, _, _, _ in CHAIN}
    lo = min(min(x) for x in led.values())
    hi = max(max(x) for x in list(alone.values()) + list(led.values()))
    ends = dict([("alone " + v, alone[v][-1]) for v in alone] + [("led " + v, led[v][-1]) for v in led])
    ys = apart(ends, 0.065 * (hi - lo))
    plots = []
    for v, c, m, name in CHAIN:
        plots.append("\\addplot[%s, line width=0.7pt, densely dashed, mark=%s, mark size=1.1pt, mark options={solid, fill=white}] coordinates {%s};" % (c, m, " ".join("(%d,%.4f)" % (s, y) for s, y in zip(cs, alone[v]))))
        plots.append("\\addplot[%s, line width=0.9pt, mark=%s, mark size=1.3pt] coordinates {%s};" % (c, m, " ".join("(%d,%.4f)" % (s, y) for s, y in zip(cs, led[v]))))
        plots.append("\\node[anchor=west, font=\\sffamily\\tiny, text=black] at (axis cs:%.2f,%.3f) {%s alone};" % (ct + 0.15, ys["alone " + v], name))
        plots.append("\\node[anchor=west, font=\\sffamily\\tiny, text=black] at (axis cs:%.2f,%.3f) {%s, in a chain};" % (ct + 0.15, ys["led " + v], name))
    c = r"""\begin{axis}[name=chain, at={(loss.outer south west)}, anchor=outer north west, yshift=-9mm, width=0.47\linewidth, height=56mm, xmin=%.1f, xmax=%.1f, ymin=%.1f, ymax=%.1f, xtick={%s}, xticklabels={%s},
  xlabel={tokens read}, ylabel={bits per token, as counted}, title={c\enspace Alone, and starting from the shorter view},
  %s, ymajorgrids, grid style={ilmgrey!25}, clip=false]
%s
\end{axis}""" % (cs[0] - 0.4, ct + 0.4, int(lo * 2) / 2, int(hi * 2 + 1) / 2, ",".join(str(s) for s in cs), ",".join("$2^{%d}$" % s for s in cs), AXIS, "\n".join(plots))

    by = {v: [C[ct]["chain"][str(float(s))][v] for s in strengths] for v, _, _, _ in CHAIN}
    lo2, hi2 = min(min(x) for x in by.values()), max(max(x) for x in by.values())
    ys2 = apart({v: by[v][-1] for v in by}, 0.06 * (hi2 - lo2))
    plots = []
    for v, c_, m, name in CHAIN:
        plots.append("\\addplot[%s, line width=0.9pt, mark=%s, mark size=1.3pt] coordinates {%s};" % (c_, m, " ".join("(%g,%.4f)" % (s, y) for s, y in zip(strengths, by[v]))))
        plots.append("\\node[anchor=west, font=\\sffamily\\tiny, text=black] at (axis cs:%.2f,%.3f) {ending at %s};" % (strengths[-1] * 1.15, ys2[v], name))
    ticks = {0.125: "$\\frac{1}{8}$", 0.25: "$\\frac{1}{4}$", 0.5: "$\\frac{1}{2}$"}
    d = r"""\begin{axis}[name=strength, at={(chain.outer north east)}, anchor=outer north west, xshift=16mm, width=0.40\linewidth, height=56mm, xmode=log, log basis x=2, xmin=%g, xmax=%g, ymin=%.1f, ymax=%.1f,
  xtick={%s}, xticklabels={%s}, xlabel={strength of the start, in answers}, ylabel={bits per token after $2^{%d}$ tokens}, title={d\enspace How strongly a count starts},
  %s, ymajorgrids, grid style={ilmgrey!25}, clip=false]
%s
\end{axis}""" % (strengths[0] / 1.3, strengths[-1] * 1.3, int(lo2 * 5) / 5, int(hi2 * 5 + 1) / 5, ",".join("%g" % s for s in strengths), ",".join(ticks.get(s, "%g" % s) for s in strengths), ct, AXIS, "\n".join(plots))
    return c + "\n" + d + "\n", (C, cs, strengths)


if __name__ == "__main__":
    print(write())
