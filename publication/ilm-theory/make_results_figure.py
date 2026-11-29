"""Write figures/fig_etymology.tex (pgfplots) from frozen evidence: E4 learning
curves and frequency-binned differences, E5 English bins, and the memory
experiments (E6, E9, E10). Run from the repository root:
    python3 publication/ilm-theory/make_results_figure.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "references/evidence"
OUT = ROOT / "publication/ilm-theory/figures/fig_etymology.tex"


def read(p):
    p = EV / p
    return json.loads(p.read_text()) if p.exists() else None


def main():
    e4, e5 = read("e4_zh/summary.json"), read("e5_morphology/summary.json")
    mem = {v: read(f"ptlm_{v}/summary.json") for v in ("v3p", "v3m", "v3x")}
    colors = {"T": "muted", "G": "vis", "GT": "lean", "E": "cnt"}
    names = {"T": "table", "G": "glyph", "GT": "glyph + table", "E": "IDS etymology"}
    L = [r"\documentclass[tikz,border=6pt]{standalone}", r"\input{figstyle}", r"\begin{document}", r"\begin{tikzpicture}",
         r"\pgfplotsset{every axis/.append style={label style={font=\scriptsize},tick label style={font=\scriptsize},legend style={font=\scriptsize,draw=none,fill=none},axis lines=left,scaled ticks=false,xticklabel style={/pgf/number format/fixed}}}"]
    # (a) E4 curves
    L.append(r"\begin{axis}[name=a,width=8.6cm,height=5.6cm,xmode=log,log basis x=2,xlabel={training characters seen},ylabel={test bits per character},"
             r"legend style={at={(0.98,0.98)},anchor=north east},title={\small\textbf{a}\enspace E4: four lexicons on Chinese Wikipedia}]")
    for a in (e4 or {}).get("curves", {}):
        pts = " ".join(f"({n},{b:.4f})" for n, b in e4["curves"][a])
        L.append(rf"\addplot[{colors[a]},thick,mark=*,mark size=1.4pt] coordinates {{{pts}}};")
        L.append(rf"\addlegendentry{{{names[a]}}}")
    L.append(r"\end{axis}")
    # (b) E4 paired differences by bin
    bins = ["all", "0", "1-9", "10-99", "100-999", ">=1000"]
    lab = {"all": "all", "0": "unseen", "1-9": "1--9", "10-99": "10--99", "100-999": "100--999", ">=1000": "$\\ge$1000"}
    L.append(r"\begin{axis}[name=b,at={($(a.east)+(2.4cm,0)$)},anchor=west,width=8.6cm,height=5.6cm,xbar=0pt,bar width=4pt,"
             r"ytick={0,1,2,3,4,5},ymin=-0.7,ymax=5.7,yticklabels={" + ",".join(lab[b] for b in bins) + r"},y dir=reverse,"
             r"xlabel={paired difference against the table (bits per character)},title={\small\textbf{b}\enspace Where pixels help: by training count},"
             r"legend style={at={(0.02,0.98)},anchor=north west},legend cell align=left]")
    if e4 and e4.get("paired"):
        for key, c, nm in (("G-T", "vis", "glyph $-$ table"), ("GT-T", "lean", "glyph+table $-$ table"), ("E-T", "cnt", "IDS $-$ table")):
            if key not in e4["paired"]:
                continue
            pts = []
            for i, b in enumerate(bins):
                v = e4["paired"][key][b]["bpc"]
                if v:
                    pts.append(f"({v['mean']:.4f},{i}) -= ({v['mean'] - v['lo']:.4f},0) += ({v['hi'] - v['mean']:.4f},0)")
            L.append(rf"\addplot[fill={c}!60,draw={c},error bars/.cd,x dir=both,x explicit] coordinates {{{' '.join(pts)}}};")
            L.append(rf"\addlegendentry{{{nm}}}")
    L.append(r"\draw[muted] (axis cs:0,-0.5) -- (axis cs:0,5.5);")
    L.append(r"\end{axis}")
    # (c) E5
    L.append(r"\begin{axis}[name=c,at={($(a.south west)+(0,-2.2cm)$)},anchor=north west,width=8.6cm,height=5.2cm,xbar,bar width=6pt,"
             r"ytick={0,1,2,3,4,5,6},ymin=-0.7,ymax=6.7,yticklabels={1--9,10--99,100--999,1k--10k,$\ge$10k,rare inflected,rare other},y dir=reverse,"
             r"xlabel={token $-$ glyph log-loss (nats per word)},title={\small\textbf{c}\enspace E5: English, by memory count}]")
    if e5:
        rows = [e5["bins"][b]["token_minus_glyph_nats"] for b in ("1-9", "10-99", "100-999", "1000-9999", ">=10000")]
        rows += [e5["inflected_within_1_99"][k]["token_minus_glyph_nats"] for k in ("inflected", "not_inflected")]
        pts = " ".join(f"({v['mean']:.4f},{i}) -= ({v['mean'] - v['lo']:.4f},0) += ({v['hi'] - v['mean']:.4f},0)" for i, v in enumerate(rows))
        L.append(rf"\addplot[fill=vis!60,draw=vis,error bars/.cd,x dir=both,x explicit] coordinates {{{pts}}};")
    L.append(r"\draw[muted] (axis cs:0,-0.5) -- (axis cs:0,6.5);")
    L.append(r"\end{axis}")
    # (d) memory experiments
    L.append(r"\begin{axis}[name=d,at={($(c.east)+(2.4cm,0)$)},anchor=west,width=8.6cm,height=5.2cm,xbar,bar width=6pt,"
             r"ytick={0,1,2},ymin=-0.7,ymax=2.7,yticklabels={E6 pruned,E9 modified KN,E10 3.7$\times$ data},y dir=reverse,"
             r"xlabel={change in held log-loss vs the previous memory (nats)},title={\small\textbf{d}\enspace The count memory}]")
    rows = []
    for i, v in enumerate(("v3p", "v3m", "v3x")):
        s = mem[v]
        if s:
            b = s["paired"]["B"]["all"]["logloss"]
            if b:
                rows.append(f"({b['mean']:.4f},{i}) -= ({b['mean'] - b['lo']:.4f},0) += ({b['hi'] - b['mean']:.4f},0)")
    if rows:
        L.append(rf"\addplot[fill=good!60,draw=good,error bars/.cd,x dir=both,x explicit] coordinates {{{' '.join(rows)}}};")
    L.append(r"\draw[muted] (axis cs:0,-0.5) -- (axis cs:0,2.5);")
    L.append(r"\end{axis}")
    L += [r"\end{tikzpicture}", r"\end{document}"]
    OUT.write_text("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
