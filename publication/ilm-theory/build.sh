#!/usr/bin/env bash
# Build the ILM theory companion: original-pixel panels, every standalone
# figure PDF and the paper. Run from anywhere. Regenerating the pixel panels
# needs the repository, Python 3 with numpy and Pillow, and the Noto Sans CJK
# face used by the released model. Set SKIP_PIXELS=1 to reuse the committed
# PNG panels and only run TeX (TeX Live with pgfplots, TikZ, amsthm, pdflscape).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${SKIP_PIXELS:-0}" != "1" ]; then
  ROOT="$(cd "$HERE/../.." && pwd)"
  (cd "$ROOT" && python3 publication/ilm-theory/make_glyph_figures.py > /dev/null)
fi
cd "$HERE/figures"
for f in fig_pipeline fig_isomers fig_superposition fig_evidence fig_page_information fig_autonomy fig_specimen fig_ptlm fig_efficiency fig_etymology fig_ilmu; do
  pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" > "$f.build.log"
done
cd "$HERE"
for pass in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error ilm_theory.tex > ilm_theory.build.log
done
echo "Built $HERE/ilm_theory.pdf and $(ls figures/fig_*.pdf | wc -l) figure PDFs"
