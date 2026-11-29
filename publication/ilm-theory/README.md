# ILM theory: visual companion

`ilm_theory.pdf` is a 19-page typeset version of [`references/ilm_theory.md`](../../references/ilm_theory.md). It has theorem statements, proof sketches that follow the Lean proofs in [`formal/ilm_theory`](../../formal/ilm_theory/), and nine figures, including the registered PTLM v1–v3 experiment and the efficiency comparisons. Each figure is also a standalone PDF in `figures/`.

| Figure | File | Shows |
|---|---|---|
| 1 | `fig_pipeline.pdf` | each stage from pixels to written answer, the theorem that licenses it, and what structure it can discover |
| 2 | `fig_isomers.pdf` | original cells of *sacred*/*scared* and their byte-identical reader descriptors; letters whose order is lost at every run length |
| 3 | `fig_superposition.pdf` | tiling keeps *on*/*no* distinct, summed ink makes them identical; log₂ k! order bits |
| 4 | `fig_evidence.pdf` | 64 held books: wins on page-present words, losses on absent words, phrase coherence κ, error diagnosis |
| 5 | `fig_page_information.pdf` | compensation identity and exact page-use gap; presence-only ceiling; mixture versus product |
| 6 | `fig_autonomy.pdf` | feedback identity and the separator counterexample; reliability bound; repetition loop |
| 7 | `fig_ptlm.pdf` | the decisive experiment run on CPU: exact next run, page-use endpoints, original output pixels |
| 8 | `fig_efficiency.pdf` | E3: a standard transformer at 1×, 4× and 16× v2's CPU fitting time; E2: glyph lexicon versus token table; E1: referent rebinding by exact induction |
| 9 | `fig_specimen.pdf` | invariant meaning code plus source pointer |

All glyph pixels in figures 2 and 3 come from the deployed reader's own `Print` class. `make_glyph_figures.py` regenerates them, and `figures/glyph_figures_receipt.json` records their SHA-256 hashes and the font hash. Figures 4 and 5 use the counts in [`references/evidence/ilm_theory_numbers.json`](../../references/evidence/ilm_theory_numbers.json). Panel 5a uses schematic lengths, and the toy distributions in panel 5c are labelled as such.

```bash
./build.sh                 # regenerate pixel panels, all figure PDFs and the paper
SKIP_PIXELS=1 ./build.sh   # TeX only, reusing the PNG panels
```

The theorems state conditions and ceilings. They do not show that the current model has learned meaning. The figures and the text say what is measured and what remains hypothesis.

## Interactive page

`visual/index.html` with `visual/data.json` is an interactive version of the theory. It contains:
* the forward and backward loop, with the theorem behind each signal;
* an exact gradient-flow simulation on the simplex;
* the trained model's real gate gradients;
* the tangent kernel of the Chinese glyph lexicon;
* the registered results;
* a clickable map of every Lean result and its citations.

Rebuild its data with `python3 scripts/build_theory_visual.py`. The page reads only frozen evidence files.
