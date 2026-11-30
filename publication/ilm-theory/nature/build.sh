#!/usr/bin/env bash
# Regenerate numbers and figures from the frozen results and build the article.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 make_figures.py
pdflatex -interaction=nonstopmode -halt-on-error article.tex > build.log
pdflatex -interaction=nonstopmode -halt-on-error article.tex > build.log
echo "built $(pdfinfo article.pdf | grep Pages)"
