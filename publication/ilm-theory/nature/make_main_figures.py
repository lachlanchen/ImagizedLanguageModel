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
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EV = HERE.parents[2] / "references/evidence"
FIG = HERE / "figures"
BLOCK = 4096
# proof modules about a writer that answers from a pictured page: companion work, not used by this article
COMPANION = {"Graph", "Requests", "Reply", "Absence", "Binding", "Free", "Exchange", "Routes", "SpanEnd", "OpeningChoice", "Selector", "ScopePairs", "StandaloneEdit", "EditUtility", "RasterEscape", "UsageContrast"}

MODEL = r"""\begin{tikzpicture}[font=\sffamily\tiny, >=Stealth, x=1cm, y=1cm,
  box/.style={draw=#1, fill=#1!10, rounded corners=1.5pt, align=center, inner sep=2.5pt, minimum height=9mm},
  lane/.style={font=\sffamily\tiny\bfseries, text=ilmgrey, anchor=west}, note/.style={font=\sffamily\tiny\itshape, text=ilmgrey}]
\node[lane] at (-0.2,2.25) {READING \textemdash{} an eye that is not trained};
\node[box=ilmgrey, text width=11mm] (page) at (0.55,1.45) {page\\image};
\node[box=ilmorange, text width=23mm] (eye) at (2.95,1.45) {\textbf{the eye}\\positions in cumulative ink,\\directions of strokes};
\node[box=ilmorange, text width=24mm] (dec) at (6.0,1.45) {\textbf{the page decides}\\each form takes the sign under\\which the page is most probable};
\node[box=ilmgrey, text width=9mm] (sign) at (8.55,1.45) {signs};
\draw[->] (page) -- (eye); \draw[->] (eye) -- (dec); \draw[->] (dec) -- (sign);
\node[lane] at (0.85,0.22) {LEARNING \textemdash{} one pass, each unit by its own error};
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

    # every registered reading test: the eye's first reading against the reading after the page has decided,
    # with the lowest and the highest page of each test behind the marker
    def spread():
        out = {}
        f = EV / "e49_page_decides/result.json"
        if f.exists():
            e = json.loads(f.read_text())
            for tag, kind in (("DecUpright", "upright"), ("DecItalic", "italic"), ("DecScript", "script or display")):
                v = [r["page_decides_slant"] for r in e["latin"].values() if r["kind"] == kind]
                out[tag] = (min(v), max(v), len(v))
            v = [r["page_decides"] for r in e["chinese"].values()]
            out["DecChinese"] = (min(v), max(v), len(v))
        f = EV / "e54_line_cuts/result.json"
        if f.exists():
            e = json.loads(f.read_text())
            for tag, kind in (("CutUpright", "upright"), ("CutItalic", "italic")):
                v = [g["after"] for r in e["faces"].values() if r["kind"] == kind for g in r["pages"].values()]
                out[tag] = (min(v), max(v), len(v))
        f = EV / "e56_camera_page/result.json"
        if f.exists():
            e = json.loads(f.read_text())
            for tag, level in (("CamMedium", "medium"), ("CamHeavy", "heavy")):
                v = [r["pages"][level]["after"] for r in e["faces"].values() if level in r["pages"]]
                out[tag] = (min(v), max(v), len(v))
        f = EV / "e51_hand_from_print/result.json"
        if f.exists():
            e = json.loads(f.read_text())
            v = [r["print_alone"]["page_decides"] for r in e["pages"].values()]
            out["PrintDecides"] = (min(v), max(v), len(v))
        return out

    rows = [("upright text faces", "DecUprightFirst", "DecUpright"), ("italic faces", "DecItalicFirst", "DecItalic"),
            ("script and display faces", "DecScriptFirst", "DecScript"), ("a connected cursive (one face)", "DecCursiveFirst", "DecCursive"),
            ("Chinese faces", "DecChineseFirst", "DecChinese"), ("lines not cut into letters, upright", "CutUprightFirst", "CutUpright"),
            ("lines not cut into letters, italic", "CutItalicFirst", "CutItalic"), ("simulated camera, medium damage", "CamMediumFirst", "CamMedium"),
            ("simulated camera, heavy damage", "CamHeavyFirst", "CamHeavy"), ("handwritten characters among print", "PrintFirst", "PrintDecides")]
    if all(a in N and b in N for _, a, b in rows):
        n = len(rows)
        sp = spread()
        first = " ".join("(%s,%d)" % (N[a], n - 1 - i) for i, (_, a, _) in enumerate(rows))
        last = " ".join("(%s,%d)" % (N[b], n - 1 - i) for i, (_, _, b) in enumerate(rows))
        bands = "\n".join(r"\addplot[ilmblue!28, line width=3.2pt, forget plot] coordinates {(%.2f,%d) (%.2f,%d)};" % (100 * sp[b][0], n - 1 - i, 100 * sp[b][1], n - 1 - i)
                          for i, (_, _, b) in enumerate(rows) if b in sp)
        links = "\n".join(r"\addplot[ilmgrey!70, line width=0.6pt, forget plot] coordinates {(%s,%d) (%s,%d)};" % (N[a], n - 1 - i, N[b], n - 1 - i)
                          for i, (_, a, b) in enumerate(rows))
        labels = "\n".join(r"\node[font=\sffamily\tiny, anchor=west] at (axis cs:101.5,%d) {%s};" % (n - 1 - i, N[b]) for i, (_, _, b) in enumerate(rows))
        engine = ""  # the trained engine of E80 on the camera pages, and of E80b given the reader's preparation of them
        level_of = {"CamMedium": "medium", "CamHeavy": "heavy"}
        for file, mark, name in (("e80_trained_engine_same_pages", "diamond*", "a trained engine on the same pages"),
                                 ("e80b_trained_engine_prepared_pages", "diamond", "the engine, page prepared by the reader")):
            f = EV / file / "result.json"
            if f.exists():
                e = json.loads(f.read_text())["summary"]
                pts = " ".join("(%.1f,%d)" % (100 * e[level_of[b]][e[level_of[b]]["better_setting"]]["as_page"]["median"], n - 1 - i)
                               for i, (_, _, b) in enumerate(rows) if b in level_of)
                engine += "\\addplot[only marks, mark=%s, mark size=2.1pt, black, line width=0.6pt] coordinates {%s}; \\addlegendentry{%s}\n" % (mark, pts, name)
        ticks = ",".join("{%s}" % lab for lab, _, _ in reversed(rows))
        (FIG / "fig_reading_summary.tex").write_text(r"""\begin{tikzpicture}
\begin{axis}[width=0.66\linewidth, height=62mm, xmin=0, xmax=100, ymin=-0.6, ymax=%d.6, xtick={0,20,40,60,80,100}, ytick={0,...,%d}, yticklabels={%s},
  xlabel={characters read correctly (\%%)}, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize}, axis x line*=bottom, axis y line*=left,
  xmajorgrids, grid style={ilmgrey!25}, clip=false, legend style={font=\sffamily\tiny, draw=none, fill=none, at={(-0.75,1.01)}, anchor=south west, legend columns=3, legend cell align=left, /tikz/every even column/.append style={column sep=2mm}}]
%s
%s
\addplot[only marks, mark=o, mark size=1.6pt, ilmorange, line width=0.8pt] coordinates {%s}; \addlegendentry{at first sight}
\addplot[only marks, mark=*, mark size=1.7pt, ilmblue] coordinates {%s}; \addlegendentry{after the page has decided}
\addlegendimage{ilmblue!28, line width=3.2pt, sharp plot} \addlegendentry{lowest to highest page}
%s%s
\end{axis}
\end{tikzpicture}
""" % (n - 1, n - 1, ticks, bands, links, first, last, engine, labels))
        for tag, (lo, hi, k) in sp.items():
            num(tag + "RangeLow", 100 * lo, "{:.1f}")
            num(tag + "RangeHigh", 100 * hi, "{:.1f}")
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
            plots = "\n".join(r"\addplot[only marks, mark=*, mark size=2.2pt, %s, forget plot] coordinates {(%.0f,%d)};" % (c, v, n - 1 - i) for i, (_, v, c) in enumerate(bars))
            labels = "\n".join(r"\node[font=\sffamily\tiny, anchor=west, xshift=3pt, fill=white, inner sep=1pt] at (axis cs:%.0f,%d) {%s};" % (v, n - 1 - i, say(v)) for i, (_, v, _) in enumerate(bars))
            (FIG / "fig_ops.tex").write_text(r"""\begin{tikzpicture}
\begin{axis}[width=0.62\linewidth, height=46mm, xmode=log, xmin=3e3, xmax=3e9, ymin=-0.6, ymax=%d.6, ytick={0,...,%d}, yticklabels={%s},
  xtick={1e4,1e5,1e6,1e7,1e8,1e9}, xlabel={arithmetic operations on one token}, tick label style={font=\sffamily\tiny}, label style={font=\sffamily\scriptsize},
  axis x line*=bottom, axis y line*=left, xmajorgrids, ymajorgrids, grid style={ilmgrey!25}, clip=false]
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
        # the results this article rests on; the other modules belong to companion work on writing from a pictured page
        used = [n for n in G["nodes"] if n["module"] not in COMPANION]
        num("LeanUsed", len(used), "{:d}")
        num("LeanUsedAudited", sum(bool(n.get("audited")) for n in used), "{:d}")
        num("LeanCompanion", len(G["nodes"]) - len(used), "{:d}")

    # the small transformer against the bare counts, token by token, with an interval over blocks of the test text
    a, b = EV / "e11b_zh/pass10_targets.npz", EV / "e14/zh_targets.npz"
    if a.exists() and b.exists():
        d = np.load(a)["bits"].astype(np.float64) - np.load(b)["kn_alone"].astype(np.float64)
        n = len(d) // BLOCK
        blocks = d[:n * BLOCK].reshape(n, BLOCK).mean(axis=1)
        rng = np.random.default_rng(0)
        means = [blocks[rng.integers(0, n, n)].mean() for _ in range(2000)]
        num("TMinusKN", float(d.mean()), "{:.3f}")
        num("TMinusKNLo", float(np.percentile(means, 2.5)), "{:.3f}")
        num("TMinusKNHi", float(np.percentile(means, 97.5)), "{:.3f}")

    # what a lexicon says of characters the training text showed never or seldom, against a uniform guess
    p = EV / "e4_zh/summary.json"
    if p.exists():
        e4 = json.loads(p.read_text())
        num("UniformBits", float(np.log2(22298)), "{:.1f}")
        for arm in ("T", "G"):
            num(f"Arm{arm}Rare", e4["final"][arm]["1-9"]["bpc"], "{:.1f}")
        num("ArmUnseenTargets", e4["final"]["T"]["0"]["n"], "{:d}")
        num("ArmRareTargets", e4["final"]["T"]["1-9"]["n"], "{:d}")

    # a code of the signs built from glyph shape alone, in the view mixer (E64, Chinese Wikipedia)
    p = EV / "e64_view_mixer/result.json"
    if p.exists():
        zh = json.loads(p.read_text())["texts"]["zh"]
        f, s = zh["arm_minus_main"]["frequency"]["mean"], zh["arm_minus_main"]["shape"]["mean"]
        num("CodeFrequency", zh["arms"]["frequency"]["bits_per_character"])
        num("CodeShape", zh["arms"]["shape"]["bits_per_character"])
        num("CodeShapeShare", 100 * (1 - s / f), "{:.0f}")

    # where the network's lead over the learner with the field is made, by what the passage has shown
    p = EV / "e74_field_at_scale/gap_by_repetition.json"
    if p.exists():
        g = json.loads(p.read_text())
        num("LeadGap", g["gap"]["mean"], "{:.2f}")
        num("LeadGapLo", g["gap"]["lo"], "{:.2f}")
        num("LeadGapHi", g["gap"]["hi"], "{:.2f}")
        num("LeadTokens", g["tokens"], "{:,d}")
        num("LeadPassages", g["passages"], "{:,d}")
        for tag, key in (("New", "new"), ("Return", "returns_in_a_new_place"), ("Pair", "pair_repeats")):
            num(f"Lead{tag}Tokens", 100 * g[key]["share_of_tokens"], "{:.0f}")
            num(f"Lead{tag}Part", 100 * g[key]["part_of_the_gap"], "{:.0f}")
            num(f"Lead{tag}Gap", g[key]["gap"], "{:.2f}")
        num("LeadTripleAhead", -g["by_class"]["met before; the triple repeats"]["gap"], "{:.2f}")
        for tag, key in (("A", "0 to 15"), ("B", "16 to 63"), ("C", "64 to 255"), ("D", "256 and beyond")):
            num(f"LeadNewPlace{tag}", g["by_place_in_the_passage"][key]["new"]["gap"], "{:.2f}")

    # the lead by how many tokens of the passage stand before the target (development; scripts/dev_gap_by_position.py)
    p = EV / "minimind_baseline/gap_by_position_in_passage.json"
    if p.exists():
        g = json.loads(p.read_text())
        row = {r["tokens_before"][0]: r["learner_minus_network"] for r in g["rows"]}
        num("PlaceTokens", g["tokens"], "{:,d}")
        num("PlaceFirst", -row[0], "{:.1f}")
        num("PlaceFour", row[4], "{:.2f}")
        num("PlaceEarly", row[8], "{:.2f}")
        num("PlaceMid", row[32], "{:.2f}")
        num("PlaceLate", row[128], "{:.2f}")

    # two experts joined sign by sign and fork by fork (development; scripts/dev_overlap_within_a_branch.py)
    p = EV / "overlap_within_a_branch/result.json"
    if p.exists():
        g = json.loads(p.read_text())
        t = g["trees"]
        num("ForkTokens", g["counted_tokens"] / 1e6, "{:.1f}")
        num("ForkLocal", g["local"], "{:.3f}")
        num("ForkTopical", g["topical"]["bits"], "{:.2f}")
        num("ForkMixture", g["mixture"]["bits"], "{:.3f}")
        num("ForkProduct", g["product_sign_by_sign"]["bits"], "{:.3f}")
        num("ForkProductGain", g["local"] - g["product_sign_by_sign"]["bits"], "{:.3f}")
        num("ForkJoin", t["likeness"]["join_fork_by_fork"]["bits"], "{:.3f}")
        num("ForkJoinFrequency", t["frequency"]["join_fork_by_fork"]["bits"], "{:.3f}")
        num("ForkJoinRandom", t["random_halves"]["join_fork_by_fork"]["bits"], "{:.3f}")
        lost = [t[k]["lost_to_the_forks"] for k in ("likeness", "frequency", "random_halves")]
        kept = [100 * t[k]["share_of_the_product's_gain_kept"] for k in ("likeness", "frequency", "random_halves")]
        num("ForkLostLo", min(lost), "{:.2f}")
        num("ForkLostHi", max(lost), "{:.2f}")
        num("ForkKeptLo", min(kept), "{:.0f}")
        num("ForkKeptHi", max(kept), "{:.0f}")
        num("ForkWithCandidates", t["likeness"]["join_with_the_product_over_first_16_as_a_view"]["bits"], "{:.3f}")
        num("ForkCandidatesAmong", 100 * g["product_over_first_16"]["true_sign_among_them"], "{:.0f}")
        num("ForkCandidatesAlone", g["product_over_first_16"]["bits"], "{:.3f}")

    # the candidates' part: a short list from counted contexts, scored sign by sign with a field (development;
    # scripts/dev_candidates_sign_by_sign.py, scripts/dev_candidates_in_the_join.py)
    p = EV / "candidates_sign_by_sign/in_the_join.json"
    q = EV / "candidates_sign_by_sign/development.json"
    if p.exists() and q.exists():
        inj = {(r["arm"], r["log2_tokens"], tuple(r["followers_kept"])): r for r in json.loads(p.read_text())["rows"]}
        out = {(r["arm"], r["log2_tokens"]): r for r in json.loads(q.read_text())["rows"]}
        f, c = inj[("field", 22, (16, 32, 64))], inj[("counts", 22, (16, 32, 64))]
        o = out[("field_m4", 22)]
        num("CandAmong", 100 * o["sign_among_the_candidates"], "{:.0f}")
        num("CandCount", o["candidates_mean"], "{:.0f}")
        num("CandOutside", -o["difference_second_half"], "{:.3f}")
        num("CandJoin", -f["difference_second_half"], "{:.3f}")
        num("CandCountsJoin", -c["difference_second_half"], "{:.3f}")
        num("CandScoring", c["difference_second_half"] - f["difference_second_half"], "{:.3f}")
        num("CandCost", f["cpu_seconds_part"] / f["cpu_seconds_learner"], "{:.2f}")
        # the design registered as E90 (two places a context, pair vectors, a vector a rate), and the first design on four times the text
        reg, far = inj.get(("field_in_pieces", 22, (16, 32, 64))), inj.get(("field_in_pieces", 24, (16, 32, 64)))
        if reg and far:
            num("CandJoinReg", -reg["difference_second_half"], "{:.3f}")
            num("CandJoinLong", -far["difference_second_half"], "{:.3f}")
        k = EV / "candidates_sign_by_sign/contexts_kept_in_place.json"
        if k.exists():
            rows = {(r["log2_tokens"], r["signs_in_the_context"]): r for r in json.loads(k.read_text())["rows"]}
            row = rows[(24, 3)]
            num("CandMet", 100 * row["met_before"], "{:.1f}")
            num("CandKept", 100 * row["in_its_place_2^22"], "{:.1f}")
            num("CandKeptTwo", 100 * row["in_one_of_two_places_2^22"], "{:.1f}")
            if (26, 3) in rows:       # the length of the registered test
                row = rows[(26, 3)]
                num("CandMetLong", 100 * row["met_before"], "{:.1f}")
                num("CandKeptLong", 100 * row["in_its_place_2^22"], "{:.1f}")
                num("CandKeptTwoLong", 100 * row["in_one_of_two_places_2^22"], "{:.1f}")
                num("CandKeptBig", 100 * row["in_one_of_two_places_2^24"], "{:.1f}")

    # the commit the availability statement points at: the one this build was made from
    try:
        head = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
        num("Commit", head)
    except Exception:
        pass
    return made
