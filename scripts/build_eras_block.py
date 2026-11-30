"""Write the "across eras" figures into the interactive theory page.

Reads the frozen results of E17, E19, E20, E21, E22 and E14c and replaces the
region between the eras markers in publication/ilm-theory/visual/index.html
(inserting it after the evidence figures the first time). Copies the lineage
image beside the page. Rerun after a result lands, then republish the page.
"""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "references/evidence"
PAGE = ROOT / "publication/ilm-theory/visual/index.html"
START, END = "<!-- eras:start -->", "<!-- eras:end -->"


def load(p):
    p = EV / p
    return json.loads(p.read_text()) if p.exists() else None


def main():
    e17, e19, e20, e21 = load("e17_cross_era/result.json"), load("e19_contextual_reading/result.json"), load("e20_sound_in_shape/result.json"), load("e21_chronology/result.json")
    e22, curve = load("e22_learning_curve_law/result.json"), load("e14/zh_learning_curve.json")["curve"]
    eras = ["oracle bone", "bronze", "Spring and Autumn", "Warring States", "seal", "clerical"]
    data = dict(
        match=dict(groups=["oracle", "bronze", "Spr. & Aut.", "Warring St.", "seal", "clerical"],
                   series=[dict(name="raw pixels, first choice", color="var(--muted)", values=[round(100 * e17["held_out"][e]["raw_pixels"]["top1"]["mean"], 2) for e in eras]),
                           dict(name="learned, first choice", color="var(--forward)", values=[round(100 * e17["held_out"][e]["learned"]["top1"]["mean"], 2) for e in eras]),
                           dict(name="learned, first ten", color="var(--m3)", values=[round(100 * e17["held_out"][e]["learned"]["top10"], 1) for e in eras])]),
        heat=dict(labels=["oracle", "bronze", "Spr. & Aut.", "Warring St.", "seal", "clerical", "print"], S=e21["measures"]["blurred_pixels"]["similarity"]),
        sound=dict(groups=["Old Chinese", "Middle Chinese", "Cantonese", "Mandarin"],
                   bits=[round(e20["common"][k]["rime"]["bits"], 2) for k in ("old_chinese", "middle_chinese", "cantonese", "mandarin")],
                   share=[round(100 * e20["common"][k]["rime"]["share_removed"], 1) for k in ("old_chinese", "middle_chinese", "cantonese", "mandarin")]),
        law=dict(fit=e22["fit"], registered=[[r["log2_training_symbols"], round(r["test_bits"], 3)] for r in curve],
                 new=[[int(p), round(v["bits"], 3)] for p, v in sorted(e22["sizes"].items()) if int(p) > 23]),
        chrono=dict(chars=e21["characters"], images=e21["images"], six=e21["measures"]["blurred_pixels"]["six_historical_stages"]["bootstrap_reference_is_unique_best"],
                    rank=e21["measures"]["blurred_pixels"]["seven_stages"]["rank_ties_against"]))
    if e19:
        names = [("shape_alone", "shape alone", "var(--muted)"), ("context_alone", "context alone", "var(--m4)"),
                 ("shape_and_context", "shape and context", "var(--good)"), ("shape_and_context_true_history", "the same, true earlier text", "var(--m3)")]
        data["read"] = dict(groups=["seal page", "clerical page"],
                            series=[dict(name=lab, color=col, values=[round(100 * e19["pages"][pg][k]["accuracy"], 1) for pg in ("seal", "clerical")]) for k, lab, col in names],
                            above=[round(e19["pages"][pg]["shape_and_context"]["minus_modern"]["mean"], 2) for pg in ("seal", "clerical")])
    read_plate = """
    <div class="plate">
      <h3>Reading an old page</h3>
      <div class="legend" id="eras-read-legend"></div>
      <div class="figure" id="eras-read"></div>
      <p class="caption">Share of re-rendered characters read correctly. Shape alone and context alone each read about 3 in 100; combined by Bayes' rule they read about 22. With the true earlier text in place of the reader's own output the figure doubles, so about half of the remaining errors are the reader's own mistakes feeding back. The page is still read %s bits per character worse than its modern form, against a registered bar of 1. <span class="lean">shape_and_context_ge_shape</span> <span class="lean">reading_stays_below</span></p>
    </div>""" % (data["read"]["above"][0] if e19 else "")
    block = START + """
<div id="eras-body" style="display:grid; gap:22px; margin-top:22px">
  <div class="plate">
    <h3>One sign in six historical stages and in print</h3>
    <div class="figure"><img src="lineage.png" alt="Eight characters (horse, cart, fish, bird, water, bright, person, king), each shown in oracle-bone, bronze, Spring and Autumn, Warring States, seal and clerical script and in modern print" style="background:#fff; border:1px solid var(--rule); border-radius:4px; padding:8px; max-width:min(100%, 560px); display:block"></div>
    <p class="caption">From the dataset's own 64&times;64 images. Columns: oracle bone, bronze, Spring and Autumn, Warring States, seal, clerical, print. For each character and stage the image shown is the medoid, the one most like the others of that stage, so the choice is by rule. The dataset holds 333,323 such images of 13,823 characters.</p>
  </div>
  <div class="plate-grid even">
    <div class="plate">
      <h3>Characters never seen, matched across stages</h3>
      <div class="legend" id="eras-match-legend"></div>
      <div class="figure" id="eras-match"></div>
      <p class="caption">An encoder trained on half of the characters matches historical images of the other half to their modern form among about 5,400 candidates. Chance is 0.02%. What transfers is the regularity of the change itself.</p>
    </div>
    <div class="plate">
      <h3>Likeness between stages</h3>
      <div class="figure" id="eras-heat"></div>
      <p class="caption">Mean similarity of the same character's images, for @@chars@@ characters attested in all six historical stages. The six stages sort into exactly their historical order from this matrix (the one order of 360 with fewest violations; @@six@@% of resamples). With print added the historical order ranks @@rank@@ of 2,520: clerical is most like Warring States writing, as palaeography holds. <span class="lean">ends_least_similar</span> <span class="lean">order_recovered</span></p>
    </div>
  </div>
  <div class="plate-grid even">@@read@@
    <div class="plate">
      <h3>The cost of quality, predicted in advance</h3>
      <div class="legend"><span><span class="swatch" style="background:var(--forward)"></span>six registered sizes</span><span><span class="swatch" style="background:var(--backward)"></span>new sizes</span><span><span class="swatch" style="background:var(--muted)"></span>power law fixed before the new sizes were built</span></div>
      <div class="figure" id="eras-law"></div>
      <p class="caption">Loss of the count memory against training text. The law <span class="math">L(n) = h + A n<sup>&minus;&gamma;</sup></span> with <span class="math">&gamma;</span> = 0.254 was fitted to the first six points and its predictions registered; the three new points fell within 0.06 bits. Halving the excess loss costs about 15 times the text. <span class="lean">halving_cost</span> <span class="lean">constant_multiplier</span></p>
    </div>
  </div>
  <div class="plate">
    <h3>Sound recorded in shape</h3>
    <div class="plate-grid even">
      <div style="min-width:0"><div class="legend"><span><span class="swatch" style="background:var(--lean)"></span>bits of the rime given by the phonetic part</span></div><div class="figure" id="eras-sound-bits"></div></div>
      <div style="min-width:0"><div class="legend"><span><span class="swatch" style="background:var(--m4)"></span>share of the rime's uncertainty removed</span></div><div class="figure" id="eras-sound-share"></div></div>
    </div>
    <p class="caption">For 8,173 characters whose reading is recorded at all four stages, predicted leave-one-out from the other characters sharing the phonetic part. The part gives more bits about older stages, which distinguish more rimes, and removes a smaller share of what there is to know. The registered prediction, that the hint is sharper for older stages, failed.</p>
  </div>
</div>
<script>
(() => {
  const D = @@json@@;
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent, text) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text != null) n.textContent = text; if (parent) parent.appendChild(n); return n; };
  const frame = (id, w, h) => { const host = document.getElementById(id); if (!host) return null; host.textContent = ""; return el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: "img" }, host); };
  const legend = (id, series) => { const host = document.getElementById(id); if (!host) return; host.innerHTML = series.map(s => `<span><span class="swatch" style="background:${s.color}"></span>${s.name}</span>`).join(""); };
  function bars(id, groups, series, max, unit, w = 520, h = 250) {
    const svg = frame(id, w, h); if (!svg) return;
    const L = 44, R = 10, T = 14, B = 34, pw = w - L - R, ph = h - T - B, gw = pw / groups.length, bw = Math.min(26, (gw - 12) / series.length);
    const y = v => T + ph - (v / max) * ph;
    const axis = el("g", { class: "axis" }, svg);
    for (let t = 0; t <= 4; t++) { const v = max * t / 4; el("line", { x1: L, x2: w - R, y1: y(v), y2: y(v), stroke: "var(--rule)", "stroke-opacity": 0.7 }, axis); el("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, axis, (Number.isInteger(v) ? v : v.toFixed(1)) + unit); }
    groups.forEach((g, i) => {
      const x0 = L + i * gw + (gw - bw * series.length) / 2;
      series.forEach((s, k) => {
        const v = s.values[i], top = y(v);
        el("rect", { x: x0 + k * bw, y: top, width: bw - 2, height: T + ph - top, fill: s.color, rx: 1.5 }, svg);
        el("text", { x: x0 + k * bw + (bw - 2) / 2, y: top - 4, "text-anchor": "middle", "font-size": 10 }, svg, v >= 10 ? Math.round(v) : v.toFixed(1));
      });
      el("text", { x: L + i * gw + gw / 2, y: h - 12, "text-anchor": "middle", "font-size": 11, fill: "var(--muted)" }, axis, g);
    });
  }
  bars("eras-match", D.match.groups, D.match.series, 40, "%"); legend("eras-match-legend", D.match.series);
  if (D.read) { bars("eras-read", D.read.groups, D.read.series, 60, "%", 520, 250); legend("eras-read-legend", D.read.series); }
  bars("eras-sound-bits", D.sound.groups, [{ color: "var(--lean)", values: D.sound.bits }], 5, "", 500, 230);
  bars("eras-sound-share", D.sound.groups, [{ color: "var(--m4)", values: D.sound.share }], 80, "%", 500, 230);
  { // heat map
    const n = D.heat.labels.length, c = 54, L = 86, T = 8, w = L + n * c + 8, h = T + n * c + 30, svg = frame("eras-heat", w, h);
    if (svg) {
      const lo = 0.59, hi = 0.77;
      D.heat.S.forEach((row, i) => row.forEach((v, j) => {
        if (i === j) return;
        const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
        el("rect", { x: L + j * c, y: T + i * c, width: c - 2, height: c - 2, fill: "var(--forward)", "fill-opacity": (0.08 + 0.86 * t).toFixed(3), rx: 2 }, svg);
        el("text", { x: L + j * c + c / 2 - 1, y: T + i * c + c / 2 + 4, "text-anchor": "middle", "font-size": 11, fill: t > 0.6 ? "var(--surface)" : "var(--ink)" }, svg, v.toFixed(2));
      }));
      D.heat.labels.forEach((s, i) => { el("text", { x: L - 8, y: T + i * c + c / 2 + 4, "text-anchor": "end", "font-size": 11, fill: "var(--muted)" }, svg, s); el("text", { x: L + i * c + c / 2 - 1, y: h - 10, "text-anchor": "middle", "font-size": 10, fill: "var(--muted)" }, svg, s.split(" ")[0]); });
    }
  }
  { // learning curve with the law
    const w = 520, h = 250, L = 44, R = 12, T = 14, B = 34, svg = frame("eras-law", w, h);
    if (svg) {
      const x = p => L + (p - 18) / 9 * (w - L - R), y = v => T + (9 - v) / 4 * (h - T - B), f = D.law.fit;
      const axis = el("g", { class: "axis" }, svg);
      for (let v = 5; v <= 9; v++) { el("line", { x1: L, x2: w - R, y1: y(v), y2: y(v), stroke: "var(--rule)", "stroke-opacity": 0.7 }, axis); el("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, axis, v); }
      for (let p = 18; p <= 26; p += 2) { const t = el("text", { x: x(p), y: h - 12, "text-anchor": "middle" }, axis); t.textContent = "2"; el("tspan", { dy: -5, "font-size": 8 }, t, p); }
      el("text", { x: w - R, y: h - 1, "text-anchor": "end", "font-size": 10, fill: "var(--muted)" }, axis, "training characters; bits per character");
      let d = ""; for (let p = 18; p <= 27; p += 0.25) d += (d ? "L" : "M") + x(p).toFixed(1) + " " + y(f.h + f.A * Math.pow(2, -f.gamma * (p - 18))).toFixed(1);
      el("path", { d, fill: "none", stroke: "var(--muted)", "stroke-width": 1.6, "stroke-dasharray": "5 4" }, svg);
      D.law.registered.forEach(([p, v]) => el("circle", { cx: x(p), cy: y(v), r: 4, fill: "var(--forward)" }, svg));
      D.law.new.forEach(([p, v]) => { el("circle", { cx: x(p), cy: y(v), r: 5, fill: "var(--surface)", stroke: "var(--backward)", "stroke-width": 2.2 }, svg); el("text", { x: x(p), y: y(v) - 10, "text-anchor": "middle", "font-size": 10 }, svg, v.toFixed(2)); });
    }
  }
})();
</script>
"""
    for key, value in dict(chars=data["chrono"]["chars"], six=round(100 * data["chrono"]["six"]), rank=data["chrono"]["rank"],
                           read=read_plate if e19 else "", json=json.dumps(data, ensure_ascii=False)).items():
        block = block.replace(f"@@{key}@@", str(value))
    block += END
    html = PAGE.read_text(encoding="utf-8")
    if START in html:
        html = html[: html.index(START)] + block + html[html.index(END) + len(END):]
    else:
        anchor = '<div id="evidence-body" style="display:grid; gap:22px"></div>'
        assert anchor in html
        html = html.replace(anchor, anchor + "\n" + block, 1)
    PAGE.write_text(html, encoding="utf-8")
    shutil.copy(ROOT / "publication/ilm-theory/nature/figures/lineage.png", PAGE.parent / "lineage.png")
    print("eras block written;", "with E19" if e19 else "without E19")


if __name__ == "__main__":
    main()
