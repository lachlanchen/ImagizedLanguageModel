"""Figures and numbers that only the article's main text uses.

Called by make_figures.py after every other number is set. Reads frozen evidence only:
  references/evidence/minimind_baseline/operations_per_token.json  (arithmetic on one token)
  references/evidence/frontier.json                                (counts against small transformers)
  references/evidence/dynamics/lean_graph.json                     (results proved, results audited)
and the numbers make_figures.py has already set (the reading tests). Writes
  figures/fig_model.tex            the learner, as a diagram
  figures/fig_reading_summary.tex  every registered reading test, first sight against the page deciding
  figures/fig_ops.tex              arithmetic spent on one token
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parents[2] / "references/evidence"
FIG = HERE / "figures"

MODEL = r"""\begin{tikzpicture}[font=\sffamily\tiny, >=Stealth, x=1cm, y=1cm,
  box/.style={draw=#1, fill=#1!10, rounded corners=1.5pt, align=center, inner sep=2.5pt, minimum height=9mm},
  lane/.style={font=\sffamily\tiny\bfseries, text=ilmgrey, anchor=west}, note/.style={font=\sffamily\tiny\itshape, text=ilmgrey}]
\node[lane] at (-0.2,2.25) {READING \textemdash{} nothing trained};
\node[box=ilmgrey, text width=11mm] (page) at (0.55,1.45) {page\\image};
\node[box=ilmorange, text width=23mm] (eye) at (2.95,1.45) {\textbf{the eye}\\positions in cumulative ink,\\directions of strokes};
\node[box=ilmorange, text width=24mm] (dec) at (6.0,1.45) {\textbf{the page decides}\\each form takes the sign under\\which the page is most probable};
\node[box=ilmgrey, text width=9mm] (sign) at (8.55,1.45) {signs};
\draw[->] (page) -- (eye); \draw[->] (eye) -- (dec); \draw[->] (dec) -- (sign);
\node[lane] at (0.85,0.22) {LEARNING \textemdash{} one pass, nothing propagated backward};
\node[box=ilmgrey, text width=11mm] (hist) at (0.55,-1.5) {signs\\so far};
\node[box=ilmblue, text width=27mm] (near) at (3.25,-0.85) {\textbf{near: counted views}\\the last signs, skips, the word,\\the longest match met before};
\node[box=ilmgreen, text width=27mm] (far) at (3.25,-2.15) {\textbf{far: a field of meaning images}\\each sign adds its image to\\sums that fade at four rates};
\node[box=ilmpurple, text width=19mm] (unit) at (6.45,-1.5) {\textbf{units}\\add the evidence;\\each learns from\\its own error};
\node[box=ilmgrey, text width=9mm] (next) at (8.55,-1.5) {next\\sign};
\draw[->] (hist.east) -- ++(0.25,0) |- (near.west); \draw[->] (hist.east) -- ++(0.25,0) |- (far.west);
\draw[->] (near.east) -- ++(0.3,0) |- ([yshift=1.5mm]unit.west); \draw[->] (far.east) -- ++(0.3,0) |- ([yshift=-1.5mm]unit.west);
\draw[->] (unit) -- (next);
\draw[->, densely dashed, ilmgrey] (sign.south) -- ++(0,-0.38) -| (hist.north);
\draw[->, densely dashed, ilmgrey] (unit.north) -- ++(0,0.25) -| (dec.south);
\node[note, anchor=west] at (6.05,0.22) {what stands before and after};
\draw[->, densely dashed, ilmgrey] (next.south) -- ++(0,-1.3) -| (hist.south);
\node[note] at (4.6,-3.02) {every sign is predicted, then counted};
\end{tikzpicture}
"""


def write(num, N):
    made = []
    (FIG / "fig_model.tex").write_text(MODEL)
    made.append("model")

    # every registered reading test: the eye's first reading against the reading after the page has decided
    rows = [("upright text faces", "DecUprightFirst", "DecUpright"), ("italic faces", "DecItalicFirst", "DecItalic"),
            ("script and display faces", "DecScriptFirst", "DecScript"), ("a connected cursive", "DecCursiveFirst", "DecCursive"),
            ("Chinese faces", "DecChineseFirst", "DecChinese"), ("lines not cut into letters, upright", "CutUprightFirst", "CutUpright"),
            ("lines not cut into letters, italic", "CutItalicFirst", "CutItalic"), ("camera page, medium damage", "CamMediumFirst", "CamMedium"),
            ("camera page, heavy damage", "CamHeavyFirst", "CamHeavy"), ("handwriting, knowing only print", "PrintFirst", "PrintDecides")]
    if all(a in N and b in N for _, a, b in rows):
        n = len(rows)
        first = " ".join("(%s,%d)" % (N[a], n - 1 - i) for i, (_, a, _) in enumerate(rows))
        last = " ".join("(%s,%d)" % (N[b], n - 1 - i) for i, (_, _, b) in enumerate(rows))
        links = "\n".join(r"\addplot[ilmgrey!60, line width=0.8pt, forget plot] coordinates {(%s,%d) (%s,%d)};" % (N[a], n - 1 - i, N[b], n - 1 - i)
                          for i, (_, a, b) in enumerate(rows))
        labels = "\n".join(r"\node[font=\sffamily\tiny, anchor=west] at (axis cs:101.5,%d) {%s};" % (n - 1 - i, N[b]) for i, (_, _, b) in enumerate(rows))
        ticks = ",".join("{%s}" % lab for lab, _, _ in reversed(rows))
        (FIG / "fig_reading_summary.tex").write_text(r"""\begin{tikzpicture}
\begin{axis}[width=0.66\linewidth, height=60mm, xmin=10, xmax=100, ymin=-0.6, ymax=%d.6, xtick={20,40,60,80,100}, ytick={0,...,%d}, yticklabels={%s},
  xlabel={characters read correctly (\%%)}, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, axis x line*=bottom, axis y line*=left,
  xmajorgrids, grid style={ilmgrey!25}, clip=false, legend style={font=\sffamily\tiny, draw=none, fill=none, at={(0.0,1.01)}, anchor=south west, legend columns=2, legend cell align=left, /tikz/every even column/.append style={column sep=3mm}}]
%s
\addplot[only marks, mark=o, mark size=1.6pt, ilmorange, line width=0.8pt] coordinates {%s}; \addlegendentry{at first sight}
\addplot[only marks, mark=*, mark size=1.7pt, ilmblue] coordinates {%s}; \addlegendentry{after the page has decided}
%s
\end{axis}
\end{tikzpicture}
""" % (n - 1, n - 1, ticks, links, first, last, labels))
        made.append("reading summary")

    p = EV / "minimind_baseline/operations_per_token.json"
    if p.exists():
        ops = json.loads(p.read_text())
        if "learner_e74" in ops:
            full, net = ops["learner_e74"]["operations_per_token"], ops["network"]
            num("OpsFull", round(full, -3), "{:,.0f}")
            num("OpsRatioFull", round(net["operations_per_token_to_train"] / full, -2), "{:,.0f}")
            num("OpsNetworkRead", net["operations_per_token_to_read"] / 1e6, "{:.0f}")
            num("OpsReadRatioFull", round(net["operations_per_token_to_read"] / full, -1), "{:,.0f}")
            bars = [("the learner, counted views", ops["learner_e65"]["operations_per_token"], "ilmblue"),
                    ("with the memory used better", ops["learner_e70"]["operations_per_token"], "ilmblue"),
                    ("with the field, learning included", full, "ilmgreen"),
                    ("the network, to read a token", net["operations_per_token_to_read"], "ilmred"),
                    ("the network, to train on a token", net["operations_per_token_to_train"], "ilmred")]

            def say(v):
                return "%.0f million" % (v / 1e6) if v >= 1e6 else "{:,.0f}".format(round(v, -3))

            n = len(bars)
            plots = "\n".join(r"\addplot[fill=%s, draw=none, forget plot] coordinates {(%.0f,%d)};" % (c, v, n - 1 - i) for i, (_, v, c) in enumerate(bars))
            labels = "\n".join(r"\node[font=\sffamily\tiny, anchor=west] at (axis cs:%.0f,%d) {\,%s};" % (v, n - 1 - i, say(v)) for i, (_, v, _) in enumerate(bars))
            (FIG / "fig_ops.tex").write_text(r"""\begin{tikzpicture}
\begin{axis}[width=0.62\linewidth, height=44mm, xbar, bar shift=0pt, xmode=log, log origin=infty, xmin=1e3, xmax=2e10, ymin=-0.6, ymax=%d.6, bar width=6pt, ytick={0,...,%d}, yticklabels={%s},
  xtick={1e3,1e5,1e7,1e9}, xlabel={arithmetic operations on one token}, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize},
  axis x line*=bottom, axis y line*=left, clip=false]
%s
%s
\end{axis}
\end{tikzpicture}
""" % (n - 1, n - 1, ",".join("{%s}" % b[0] for b in reversed(bars)), plots, labels))
            made.append("operations")

    p = EV / "frontier.json"
    if p.exists():
        F = json.loads(p.read_text())
        zh, cun = F["zh"], F["cuneiform"]
        num("FrontZhLower", zh["systems"][0]["against_transformer"]["multiplier_lower_bound"], "{:,.0f}")
        num("FrontZhCountsCPU", zh["systems"][0]["cpu_seconds"], "{:.0f}")
        num("FrontZhSystemLower", zh["systems"][1]["against_transformer"]["multiplier_lower_bound"], "{:,.0f}")
        num("FrontZhOnePass", int(zh["at_transformer_one_pass_quality"]["compute_multiplier"].rstrip("x")), "{:,d}")
        c = cun["at_transformer_final_quality"]
        num("FrontCun", int(c["compute_multiplier"].rstrip("x")), "{:,d}")
        num("FrontCunData", int(c["data_multiplier"].rstrip("x")), "{:d}")
        num("FrontCunNetBits", c["transformer_bits"], "{:.2f}")
        num("FrontCunCountBits", c["count_memory_bits"], "{:.2f}")
        num("FrontCunCountCPU", c["count_memory_cpu_seconds"], "{:.2f}")
        num("FrontCunNetCPU", c["transformer_cpu_seconds"], "{:,.0f}")

    p = EV / "dynamics/lean_graph.json"
    if p.exists():
        G = json.loads(p.read_text())
        num("LeanResults", len(G["nodes"]), "{:d}")
        num("LeanAudited", G["audited"], "{:d}")
        num("LeanModules", len(G["modules"]), "{:d}")
    return made
