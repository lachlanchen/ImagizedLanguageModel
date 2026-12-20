# Language Is Image

[Read the article](manuscript.pdf) · [Run the reader](https://github.com/lachlanchen/EquiSymbol/blob/main/READING.md) · [Inspect the figures](evidence/visual_output_figure_index.json) · [Earlier editions](versions/README.md)

A reader can copy a character perfectly and still choose the wrong one. The experiments separate recognising an unfamiliar form, finding evidence on a page and returning it in a response. The reader keeps each mark as an image that can be used in another question, including marks that have no assigned character code.

## Reading guide

The main argument occupies pages 1–14. The PDF bookmarks lead to the controls, historical scripts, independent models and open writing tests in the extended results.

- Pages 1–4 show what survives a change of font, question or page. The examples include the marks that the reader actually returned.
- Pages 5–6 compare two readers given the same instruction to answer briefly. Training the reader to revisit the page increased exact answers from 31 to 106 of 172 printed English questions. Counting answers embedded in longer replies changed the ranking.
- Page 7 tests a choice between the picture, the proposed glyphs and both. The chosen view gave a correct reply in the requested format on both prints for 438 of 768 questions. The photograph alone did so for 247. Relaxing the format favoured the glyphs alone.
- Pages 8–14 examine unusual marks, question guidance, inference cost and the limits of predicting visual features.

These experiments include pretrained language weights. The fitted page update and its parameter count describe only the added component. The [page model](https://github.com/lachlanchen/EquiSymbol/tree/main/models/glyph-stream/follow-ink) and [print experiment](https://github.com/lachlanchen/EquiSymbol/tree/main/evidence/stream-v1/print-reading) have separate training and evaluation records.

## Reproduce the article

Use the project Python environment, TeX Live and latexmk. From the repository root run

```sh
git submodule update --init RadialSpacesLearning
python3 publication/ilm-nature/build_current_article.py
```

[Source](manuscript.tex) · [Editable figures](figures/) · [Stream experiment records](evidence/stream_figures.json) · [Article checks](evidence/glyph_stream_article.json)

The build checks original output images against the displayed figures. The stream checks also validate the numerical sources, table entries and chart workbooks. The two current PDF names contain the same article. This is a research manuscript.
