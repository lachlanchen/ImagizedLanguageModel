"""A sign blurred instead of dropped: counted views in which the farthest sign of a context is known only by a few bits
of where its vector lies. Numbers for the text and the supplement's figure, from the development record
(references/evidence/like_contexts/development.json) and, when it exists, the registered test E89
(references/evidence/e89_like_contexts/result.json). Nothing is written when the development record is absent."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parents[2] / "references/evidence"
MILLION = 1 << 20

COLOURS = "\\definecolor{vizblue}{HTML}{257DE0}\\definecolor{vizorange}{HTML}{F47230}\\definecolor{vizaqua}{HTML}{00B894}\n"
AXIS = (r"tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, title style={font=\sffamily\scriptsize\bfseries, yshift=-3pt, at={(0,1)}, anchor=south west}, "
        r"axis x line*=bottom, axis y line*=left")


def write(num=None):
    f = EV / "like_contexts/development.json"
    if not f.exists():
        return False
    arms = {a["arm"]: a for a in json.loads(f.read_text())["arms"]}
    gain = lambda a: -arms[a]["minus_base_second_half"]
    r = EV / "e89_like_contexts/result.json"
    R = json.loads(r.read_text()) if r.exists() else None

    # a: by how many codes the third sign back is known (development; learner of counted views)
    bars = [("one class of the tree", "h23", "ilmgrey"), ("one code", "k23c1b3", "vizorange"), ("two codes", "k23c2b3", "vizblue!45"), ("four codes", "k23c4b3", "vizblue!70"), ("eight codes", "k23b3", "vizblue")]
    a = r"""\begin{axis}[name=codes, width=0.36\linewidth, height=46mm, xbar, bar shift=0pt, bar width=5pt, xmin=0, xmax=0.17, xtick={0,0.05,0.1,0.15},
  xticklabel style={/pgf/number format/fixed}, ytick={%s}, yticklabels={%s}, ymin=-0.6, ymax=%.1f, xlabel={bits per token gained}, title={a\enspace How the sign is known},
  nodes near coords={\pgfmathprintnumber[fixed, fixed zerofill, precision=3, assume math mode=true]{\pgfplotspointmeta}}, nodes near coords style={font=\sffamily\tiny, text=black},
  %s, xmajorgrids, grid style={ilmgrey!25}]
%s
\end{axis}""" % (",".join(str(i) for i in range(len(bars))), ",".join("{" + n + "}" for n, _, _ in reversed(bars)), len(bars) - 0.4, AXIS,
                 "\n".join("\\addplot[fill=%s, draw=none] coordinates {(%.4f,%d)};" % (c, gain(k), len(bars) - 1 - i) for i, (_, k, c) in enumerate(bars)))

    # b: the gain through the stream (development): each million tokens read, for the change and its controls
    lines = [("blurred by company", "k23mix", "vizblue", "*", 2), ("blurred at random", "krandom", "vizorange", "square*", -2), ("dropped", "kconst", "ilmgrey", "triangle*", 2.5), ("kept exactly", "kexact", "vizaqua", "diamond*", -2.5)]
    lines = [L for L in lines if L[1] in arms and arms[L[1]].get("by_block")]
    if len(lines) < 4:  # before the controls were run
        lines = [("eight codes, mixed widths", "k23mix", "vizblue", "*", 0), ("one code", "k23c1b3", "vizorange", "square*", 0), ("one class", "h23", "ilmgrey", "triangle*", 0)]
    plots = []
    for name, k, c, mark, up in lines:
        blk = arms[k]["by_block"]
        plots.append("\\addplot[%s, line width=0.9pt, mark=%s, mark size=1.2pt] coordinates {%s} node[pos=1, anchor=west, font=\\sffamily\\tiny, text=black, xshift=1pt, yshift=%.1fpt] {%s};"
                     % (c, mark, " ".join("(%d,%.4f)" % (i + 1, -v) for i, v in enumerate(blk)), up, name))
    b = r"""\begin{axis}[name=stream, at={(codes.outer north east)}, anchor=outer north west, xshift=2mm, width=%s\linewidth, height=46mm, xmin=0.5, xmax=%.1f, ymin=0, ymax=0.17,
  xtick={1,...,8}, ytick={0,0.05,0.1,0.15}, yticklabel style={/pgf/number format/fixed}, xlabel={million tokens read}, ylabel={bits per token gained}, title={b\enspace The far sign of the sixteen views},
  %s, ymajorgrids, grid style={ilmgrey!25}, clip=false]
%s
\end{axis}""" % ("0.34" if R else "0.50", 8.3, AXIS, "\n".join(plots))

    c = ""
    if R:  # c: the registered test, beside the learned field, tokens 2^25 to 2^26 in blocks of 2^22
        step, first = (1 << 22) / 1e6, R["measured"]["first"] / 1e6
        pl = []
        for name, k, col, mark in (("sixteen views, eight codes", "tok_like", "vizblue", "*"), ("two views, one code", "tok_one", "vizorange", "square*")):
            blk = R["by_block_of_2_22"][k]
            pl.append("\\addplot[%s, line width=0.9pt, mark=%s, mark size=1.2pt] coordinates {%s} node[pos=1, anchor=west, font=\\sffamily\\tiny, text=black, xshift=1pt] {%s};"
                      % (col, mark, " ".join("(%.2f,%.4f)" % (first + (i + 0.5) * step, -v) for i, v in enumerate(blk)), name))
        top = max(0.02, 1.25 * max(-v for k in ("tok_like", "tok_one") for v in R["by_block_of_2_22"][k]))
        c = r"""
\begin{axis}[name=registered, at={(stream.outer north east)}, anchor=outer north west, xshift=14mm, width=0.34\linewidth, height=46mm, xmin=%.1f, xmax=%.1f, ymin=%.3f, ymax=%.3f,
  yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, scaled y ticks=false, xlabel={million tokens read}, ylabel={bits per token gained}, title={c\enspace Beside the learned field (E89)},
  %s, ymajorgrids, grid style={ilmgrey!25}, clip=false]
\addplot[ilmgrey, line width=0.4pt, forget plot] coordinates {(%.1f,0) (%.1f,0)};
%s
\end{axis}""" % (first, first + 8 * step, min(0.0, 1.25 * min(-v for k in ("tok_like", "tok_one") for v in R["by_block_of_2_22"][k])), top, AXIS, first, first + 8 * step, "\n".join(pl))

    (HERE / "figures/fig_blur.tex").write_text("% generated by make_blur_figure.py from references/evidence/like_contexts and e89_like_contexts; do not edit\n"
                                               + COLOURS + "\\begin{tikzpicture}\n" + a + "\n" + b + c + "\n\\end{tikzpicture}\n")
    if num:
        for tag, k in (("Class", "h23"), ("One", "k23c1b3"), ("Two", "k23c2b3"), ("Four", "k23c4b3"), ("Eight", "k23b3"), ("Mix", "k23mix"), ("SevenBits", "k23b7"), ("TwoBlurred", "kA"),
                       ("FourthPlace", "s234"), ("ThirdPlaceBase", "s23"), ("Joint", "i3"), ("Field", "f_k23mix"), ("ThirdOnly", "k3b3"), ("SecondOnly", "k2b3")):
            num("BlurDev" + tag, gain(k), "{:.3f}")
        num("BlurDevMixFirst", -arms["k23mix"]["by_block"][0], "{:.3f}")
        num("BlurDevMixLast", -arms["k23mix"]["by_block"][-1], "{:.3f}")
        num("BlurDevFieldFirst", -arms["f_k23mix"]["by_block"][0], "{:.3f}")
        num("BlurDevFieldLast", -arms["f_k23mix"]["by_block"][-1], "{:.3f}")
        num("BlurDevCpu", arms["k23mix"]["cpu_seconds"] / arms["base"]["cpu_seconds"], "{:.2f}")
        if all(k in arms for k in ("kexact", "krandom")):  # the controls: more tables of the exact contexts; random partitions
            num("BlurDevExact", gain("kexact"), "{:.3f}")
            num("BlurDevRandom", gain("krandom"), "{:.3f}")
            num("BlurDevPooling", gain("krandom") - gain("kexact"), "{:.3f}")
            num("BlurDevLikeness", round(gain("k23mix"), 3) - round(gain("krandom"), 3), "{:.3f}")
            num("BlurDevExactShare", 100 * gain("kexact") / gain("k23mix"), "{:.0f}")
            num("BlurDevExactFirst", -arms["kexact"]["by_block"][0], "{:.3f}")
            num("BlurDevExactLast", -arms["kexact"]["by_block"][-1], "{:.3f}")
            pool = [e - r for e, r in zip(arms["kexact"]["by_block"], arms["krandom"]["by_block"])]
            num("BlurDevPoolingLeast", min(pool), "{:.3f}")
            num("BlurDevPoolingMost", max(pool), "{:.3f}")
        if all(k in arms for k in ("kexact", "kconst", "krandom")):  # the far sign kept, dropped, blurred at random, blurred by company
            end = "kexact" if gain("kexact") >= gain("kconst") else "kconst"
            num("BlurDevEnds", gain(end), "{:.3f}")
            num("BlurDevBlurring", round(gain("krandom"), 3) - round(gain(end), 3), "{:.3f}")
            num("BlurDevEndsShare", 100 * gain(end) / gain("k23mix"), "{:.0f}")
            more = [e - r for e, r in zip(arms[end]["by_block"], arms["krandom"]["by_block"])]
            num("BlurDevBlurringLeast", min(more), "{:.3f}")
            num("BlurDevBlurringMost", max(more), "{:.3f}")
            num("BlurDevConstFirst", -arms["kconst"]["by_block"][0], "{:.3f}")
            num("BlurDevConstLast", -arms["kconst"]["by_block"][-1], "{:.3f}")
        if all(k in arms for k in ("big", "bigk")):  # no new view and every table twice the size; and that with the sixteen blurred views
            num("BlurDevBig", gain("big"), "{:.3f}")
            num("BlurDevBigBoth", gain("bigk"), "{:.3f}")
            num("BlurDevOverBig", round(gain("bigk"), 3) - round(gain("big"), 3), "{:.3f}")
            num("BlurDevBigFirst", -arms["big"]["by_block"][0], "{:.3f}")
            num("BlurDevBigLast", -arms["big"]["by_block"][-1], "{:.3f}")
        if all(k in arms for k in ("big", "bigk", "bigc", "bigx", "bigr")):  # the same three parts beside tables twice the size
            over = lambda k: round(gain(k), 3) - round(gain("big"), 3)
            end = "bigx" if gain("bigx") >= gain("bigc") else "bigc"
            num("BlurDevBigExact", over("bigx"), "{:.3f}")
            num("BlurDevBigConst", over("bigc"), "{:.3f}")
            num("BlurDevBigRandom", over("bigr"), "{:.3f}")
            num("BlurDevBigEnds", over(end), "{:.3f}")
            num("BlurDevBigBlurring", round(gain("bigr"), 3) - round(gain(end), 3), "{:.3f}")
            num("BlurDevBigLikeness", round(gain("bigk"), 3) - round(gain("bigr"), 3), "{:.3f}")
            num("BlurDevBigEndsShare", 100 * over(end) / over("bigk"), "{:.0f}")
        for tag, k in (("RandomOne", "krandom1"), ("Learned", "klearned"), ("Const", "kconst"), ("FieldExact", "f_kexact"), ("FieldRandom", "f_krandom"), ("FieldConst", "f_kconst")):
            if k in arms:
                num("BlurDev" + tag, gain(k), "{:.3f}")
        Z = json.loads(f.read_text()).get("chinese_characters")
        if Z:
            zh = {a["arm"]: a for a in Z["arms"]}
            num("BlurZhBase", zh["base"]["validation"], "{:.2f}")
            for tag, k in (("Random", "random"), ("Company", "company"), ("Shape", "shape"), ("Both", "both"), ("CompanySixteen", "company16")):
                if k in zh:
                    num("BlurZh" + tag, -zh[k]["minus_base"], "{:.3f}")
        if R:
            D, A, P = R["differences"], R["arms"], R["predictions"]
            d = D["like_minus_control"]
            num("BlurGain", -d["mean"], "{:.3f}")
            num("BlurGainLo", -d["hi"], "{:.4f}")
            num("BlurGainHi", -d["lo"], "{:.4f}")
            num("BlurOne", -D["one_minus_control"]["mean"], "{:.3f}")
            num("BlurOverOne", -D["like_minus_one"]["mean"], "{:.3f}")
            num("BlurRatio", D["like_minus_control"]["mean"] / D["one_minus_control"]["mean"], "{:.1f}")
            num("BlurThird", -D["like_minus_control_third_quarter"]["mean"], "{:.3f}")
            num("BlurLast", -D["like_minus_control_last_quarter"]["mean"], "{:.3f}")
            num("BlurPlain", -D["like_minus_plain"]["mean"], "{:.3f}")
            num("BlurCpu", A["tok_like"]["cpu_seconds"] / A["tok_svec_reset"]["cpu_seconds"], "{:.2f}")
            num("BlurMoreGb", A["tok_like"]["peak_gb"] - A["tok_svec_reset"]["peak_gb"], "{:.2f}")
            num("BlurHeld", sum(bool(v) for v in P.values()), "{:d}")
            num("BlurPredictions", len(P), "{:d}")
            for tag, k in (("HeldGain", "blurred_signs_help_beside_the_field"), ("HeldFade", "the_gain_does_not_fade"), ("HeldCodes", "several_codes_not_a_class"), ("HeldCost", "cost")):
                if P[k]:
                    num("Blur" + tag, 1, "{:d}")
    return True


if __name__ == "__main__":
    print(write())
