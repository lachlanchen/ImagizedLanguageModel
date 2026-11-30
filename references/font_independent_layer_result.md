# E30: a font-independent layer (result)

**Both registered decisions fail. Read by the layer alone, a serif page the layer never saw costs 0.37 bits more than the canonical page (bar 0.10), and the two cursive faces are hardly read at all (35% and 21% of tokens; bar 0.50 bits, measured 3.4 and 4.2). With the reader's own context the serif page is read at 99.1% of tokens and costs 0.07 bits; the cursive pages stay far outside. A layer trained on seven faces carries print to an unseen print face, with context, and does not carry it to an unseen cursive style.**

[Protocol](font_independent_layer_protocol.md) · [frozen result](evidence/e30_font_independent_layer/result.json) · code `scripts/e30_font_independent_layer.py` · weights `models/e30_font_layer/` · theory `formal/ilm_theory/IlmTheory/Invariance.lean`

## Registered endpoints

Tokens read correctly on the test page (262,144 targets) and bits per character above the canonical page's 5.860, with 95% article-bootstrap intervals. A character the face lacks is shown in the canonical face.

| Held-out face | reader | characters of the face | tokens of the page | bits above canonical |
|---|---|---|---|---|
| **Noto Serif** (print; 21,749 characters, 96% of tokens) | raw pixels | 74.8% | 75.6% | 1.41 [1.25, 1.55] |
| | untrained encoder | 53.1% | 47.7% | 2.99 |
| | **layer** | **96.6%** | **94.5%** | **0.37 [0.29, 0.50]** |
| | layer with context (β = 4) | | 99.1% | 0.07 [0.04, 0.11] |
| **ZCOOL QingKe HuangYou** (display; 9,351; 94%) | raw pixels | 2.5% | 12.1% | 4.57 |
| | layer | 34.7% | 42.0% | 3.18 [2.87, 3.44] |
| **Zhi Mang Xing** (cursive; 6,938; 82%) | raw pixels | 0.4% | 18.2% | 4.44 |
| | layer | 21.8% | 35.3% | 3.45 [3.01, 3.83] |
| | layer with context (β = 2) | | 61.9% | 2.38 [2.10, 2.63] |
| **Liu Jian Mao Cao** (cursive; 6,938; 82%) | raw pixels | 0.3% | 16.9% | 4.42 |
| | layer | 4.7% | 20.6% | 4.17 [3.68, 4.57] |
| | layer with context (β = 2) | | 35.8% | 4.09 [3.55, 4.56] |

The token columns include the tokens shown in the canonical face (4%, 6%, 18% and 18% of the page), which is why a face read at 5% of its characters still shows 21% of tokens.

Training: 4,000 updates of 256 images from seven faces (87,588 renderings), 3,268 CPU-seconds.

## Decisions, as registered

* Font-independent for print (serif within 0.10 bits, layer alone): **no** (0.37).
* Extends to handwriting styles (both cursive faces within 0.50 bits): **no** (3.45 and 4.17; with context 2.38 and 4.09).

## What the serif errors are (descriptive, after the fact)

The layer misreads 740 of the serif face's characters, 4.0% of the page's tokens. Ten signs give half of those tokens and forty give 88%:

`7`→`７`, `i`→`j`, `·`→`･`, `o`→`ο` (Greek), `r`→`г` (Cyrillic), `河`→`袔`, `天`→`夭`, `海`→`诲`, `l`→`1`, `高`→`髙`, `全`→`仝`, `但`→`伹`, `A`→`Δ`, `,`→`﹐`, `口`→`ロ` (katakana) …

A third of the page's Latin letters are misread, 5.5% of its digits and 2.5% of its Chinese characters. Most of these are pairs of signs in the 22,298-sign inventory that share a form, or nearly do. This is the case of `canonical_layer_iff_legible`: when two signs have one form, no reader of shape alone can be exact.

The inventory is not legible even in its own canonical face. 605 signs have a canonical cell identical to another sign's (`大` and the Kangxi radical `⼤`, `日` and `⽇`, the kinds of space); they are 5.1% of test tokens. Reading the *canonical* page through the layer, or through raw pixels, already gets 1.6% of tokens wrong and costs 0.087 bits. So 0.09 of the serif page's 0.37 bits is owed to the inventory, not to the serif face, and the 0.10-bit bar was not reachable by any shape-only reader with this inventory by a margin of only 0.01. With context the serif page costs 0.07 bits, less than the canonical page read by shape alone.

## Reading

* **Print to print works once context is used.** 75.6% (raw pixels) → 94.5% (layer) → 99.1% (layer and context).
* **Seven faces do not span cursive.** The cursive faces differ from every training face far more than the serif face does; by `covered_face_read_exactly`, a new face is read when it lies within the margin of some training face, and these do not. The display face is in between.
* The registered architecture choice stands: the layer returns candidates, context chooses.

## Limits

* One held-out print face, one display face and two cursive faces; each is one designer's hand, drawn carefully, not real handwriting.
* The canonical-collision analysis and the confusion list were computed after the registered endpoints and are descriptive.
* Real handwriting and historic forms are tested in [E33](one_layer_protocol.md); whether more training faces buy unseen styles is tested in [E35](font_coverage_protocol.md).
