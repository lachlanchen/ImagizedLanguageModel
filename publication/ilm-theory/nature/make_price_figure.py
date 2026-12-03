"""What a counted view pays for its contexts (IlmTheory/Price.lean), measured: the loss of single views of the history
as counted, the least any fixed rates of that view give in hindsight, and their difference, at several sizes of text.
Numbers for the text, the supplement's figure and the long paper's table, from
references/evidence/price_of_views/result.json (scripts/measure_price_of_views.py). Nothing is written when it is absent."""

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

    (HERE / "figures/fig_price.tex").write_text("% generated by make_price_figure.py from references/evidence/price_of_views; do not edit\n" + COLOURS + "\\begin{tikzpicture}\n" + a + "\n" + b + "\n\\end{tikzpicture}\n")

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
    return True


if __name__ == "__main__":
    print(write())
