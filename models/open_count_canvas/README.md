# Scoring a new spelling on a definition canvas

The open count writer takes a four-row English page and returns a definition PNG. It uses the fitted canvas vocabulary, copy actions and length distribution. At every blank position it assigns 1/64 of the probability to a spelling process, so even a word that has never appeared in the vocabulary or on the page can receive a finite log probability. The spelling alphabet comprises 94 nonwhite printable glyphs. The length of a definition still has the fitted support of the original canvas. [Protocol](../../references/open_canvas_protocol.md) · [Canvas fit](../masked_count_definition/fit.json)

From the repository root, use a native four-row source PNG and a new output directory. The first command fills the highest-confidence blank at each step. The second draws a length and then draws each word from its conditional distribution with a fixed random seed.

```sh
python -m scripts.write_open_count_definition page.png --mode infill --out-dir prediction
python -m scripts.write_open_count_definition page.png --mode left --sample-seed 17 --out-dir sample
python -m scripts.write_open_count_definition page.png --canvas '[null,"of",null]' --position 0 --word-png word.png
```

The word query accepts either a native one-word answer strip or a printable word via `--word`. It returns the probability and its base-two logarithm at the indicated zero-based blank. Omitting the position queries the next reveal site. For extremely long words the linear probability can round to zero in float64. The logarithm remains finite. On a synthetic four-row input, a 2,048-glyph word gave a log probability of −18,233.35 bits.

`Model.score(page_png, words, mode)` returns the joint loss in bits, including the probability of the supplied length. It inserts the actual target word after scoring each selected position. An unseen word remains visible as an unknown neighbour on subsequent steps. Seeded generation samples from both mixture components and both use the same pictured word surface when their predictions coincide. [Runtime](../../ilm/open_count_canvas.py) · [CLI](../../scripts/write_open_count_definition.py) · [Normalization and clamping fixtures](../../tests/test_open_count_canvas.py)

The only additional parameter file is the 1,033-byte spelling projection. Its 94 glyph counts sum to 537,314 cells across 106,517 word occurrences. These are the original `glyph_counts` and `token_count` fields in the full ordered autoregressive state. That model saw one 63-word sense beyond the canvas length limit during fitting. The loader authenticates the projection and canvas fit and restores the canvas tables. It runs on CPU with NumPy, Pillow and the original page font. [Spelling projection](spelling.json) · [Autoregressive fit](../full_definition_count/fit.json) · [Optical codec](../../ilm/derivative_ink.py)
