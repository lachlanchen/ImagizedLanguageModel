# E13: Sumerian cuneiform as image, registered protocol

Registered 29 November 2026, before any code for this test was written and before any model was fitted.

## Data

* **Corpus:** SumTablets (Simmons, Diehl Martinez & Jurafsky; CC BY 4.0), downloaded from the Hugging Face parquet export. It gives Sumerian tablets as Unicode cuneiform sign sequences, with period and genre labels:
  * train: 82,452 tablets, sha256 `a61a471e…0913`;
  * validation: sha256 `b609d89b…1f35`;
  * test: sha256 `5e405e33…5a7a`.
* **Caveat:** the dataset maps Oracc transliterations back to signs through sign-reading dictionaries. It does not record the signs on the tablets themselves.
* **Streams:** each tablet's `glyphs` field is used as given. Structural tokens (`<SURFACE>`, `<COLUMN>`, `<BLANK_SPACE>`, `<unk>`, …) each become one symbol, and line breaks become a newline symbol. Tablets are joined with a newline.
  * training: the first 2²² symbols of train, in file order;
  * development: the first 2¹⁸ of validation;
  * test: the first 2¹⁸ of test.
* **Event space Ω:** every character in Unicode's Cuneiform, Cuneiform Numbers and Punctuation, and Early Dynastic Cuneiform blocks (U+12000–U+1254F), plus every structural token and other symbol that occurs in the training stream, plus OTHER.
* **Glyphs:** Noto Sans Cuneiform Regular (sha256 `aad6f345…225a7a`), one 32×32 cell per sign. Structural tokens get fixed synthetic cells.

## Endpoints, part 1: information per sign (no neural training)

1. Inventory: the signs used in training, and |Ω|.
2. Unigram entropy of the training signs.
3. Test bits per sign of a 4-gram modified Kneser–Ney memory, built as in E11 (uniform floor ε chosen on development). The neural E4 recipe would give a sharper estimate; this is the context-entropy estimate.
4. Comparison with the measured Chinese character (6.0 bits in context, 9.65 without) and English word shape (7.0 and 9.85).

## Endpoints, part 2: glyph lexicon against table (E4 recipe)

* **Arms:** T and G, exactly as in E4: the same body, schedule (4,096 updates of 32 × 64 symbols), learning rate and seed. The training stream here is 2²² symbols, so each window is used about twice.
* **Scoring:** test bits per sign, by training count (0, 1–9, 10–99, 100–999, ≥ 1,000), with the tablet bootstrap.
* **Sign-family discovery:** in Unicode, a compound sign is named after its base sign plus an operator, for example "KA TIMES A" or "GA2 OVER GA2". The base family is the first name token after "CUNEIFORM SIGN".
  * Measure the k-NN (k = 10) family accuracy of each lexicon's sign vectors.
  * The candidate signs are those whose family has at least 2 members in Ω.
  * Compare with the family base rate.

## Predictions

* A Sumerian sign carries more information without context than a Chinese character does at a similar inventory size, if signs are polyvalent and heavily repeated in administrative formulae. Its in-context entropy should be much lower, because Ur III administrative texts are highly formulaic.
* As in E4, G beats T on unseen and rare signs and loses on frequent ones.
* G's k-NN family accuracy exceeds both T's and the base rate.

## Decision

* **The E4 pattern holds in a second, unrelated script:** G − T on the unseen and 1–9 bins has upper bounds below 0, and G's family accuracy is at least twice the base rate.
* **Otherwise,** report where the two scripts differ.

There is no checkpoint selection and no rerun.
