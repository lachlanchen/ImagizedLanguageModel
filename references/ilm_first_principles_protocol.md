# E12: language as image, first-principles tests, registered protocol

Registered 29 November 2026, before any code for these tests was written. They follow E4 and E11 ([protocol](ilm_etymology_protocol.md), [decision](evidence/e4_zh/summary.json)) and use only their frozen models, except E12c.

## Three questions

1. **What extra information does a glyph carry?**
   * *About the next character:* given the character's identity, nothing (`injective_no_excess`).
   * *About how the character behaves:* possibly a great deal. Write θ_c for the parameters of character c (its distributional behaviour) and S_c for its shape. If S → θ → Y forms a Markov chain, a Bayes learner that sees the shapes saves exactly I(Yⁿ; S) nats of log-loss on n observations. By data processing, I(Yⁿ; S) ≤ I(θ; S).
   * *Consequence:* the saving per observation is at most I(θ; S)/n. A shape prior should help most where n is small, on rare and unseen characters, and fade with data. E4 matched this: −19.8 bits on unseen characters, −3.9 on those seen 1–9 times, and losses on frequent ones. Those losses come from a separate cause, the capacity limit of a pixel function (`memorization_capacity`).
2. **Can the reader carry evidence across forms of the same character?** Chinese characters have different forms in different eras and registers: oracle bone, bronze, seal, clerical, regular, Traditional and Simplified. A table needs a separate row and separate data for each form. A pixel function can share statistics between forms to the extent that their images share structure.
3. **Is reading visual units faster?** Suppose a model spends $a\,n+b\,n^2$ to read $n$ positions. Reading $k$ symbols per position lowers the cost by a factor between $k$ and $k^2$. The bits per position rise from $h$ to about $k\,h$, while the total information of the text is fixed. A table of $k$-symbol units has $|\Omega|^k$ rows. A pixel function of a $k$-symbol patch costs the same as one for a single symbol.

## E12a: form transfer, zero-shot (frozen E4 models)

* Re-render every character of Ω in **Noto Serif CJK SC Regular**, a different stroke style from the training face. Score the frozen G and GT models on the same test text with these glyphs and no retraining.
* **Variant pairs.** Collect every Simplified–Traditional pair from Unihan `kTraditionalVariant` and `kSimplifiedVariant` with two distinct characters in Ω. Compare the cosine of the frozen G lexicon's vectors $e(c)$ for variant pairs against 10,000 random CJK pairs, and give the AUC.
* **Endpoints:**
  * test bits per character with Serif glyphs, against the training face, for G and GT, overall and by bin;
  * the variant-pair AUC.
* **Reading:** Serif within 0.5 bits of the training face means the encoder reads form-invariantly at this level of change. A variant AUC above 0.5 means pixels link historical variants without being told.

## E12b: structure discovery without labels (frozen E4 models)

* For every CJK character of Ω with a Kangxi radical, take its lexicon vector: G (pixels), E (symbolic IDS, given radicals as input), or T (table rows, for seen characters only).
* **Radical purity:** predict each character's radical by majority vote of its 10 nearest neighbours (cosine), leaving the character out, and measure the accuracy.
* **Endpoint:** k-NN radical accuracy for G, against T, against the radical base rate. E is reported as an upper reference, since its input contains the radical.
* **Reading:** G above both T and the base rate means the pixel reader discovers the radical system from shape alone.

## E12c: visual chunking, reading two characters per position (new training)

* Same data, training stream, test and event space as E4.
* **Input:** each position reads a 32×64 patch of two consecutive characters through the same patch-convolution encoder, extended to the wider cell. The body sees 32 positions per 64-character window instead of 64.
* **Output:** at each position the model predicts the next two characters with the factorisation $q(c_1,c_2)=q(c_1\mid h)\,q(c_2\mid h,c_1)$:
  * both factors are exact softmaxes over Ω through the tied glyph lexicon;
  * the second factor's state is $h$ plus the first character's glyph vector.
* **Everything else is G:** width 128, 4 layers, 4,096 updates of 32 windows, AdamW and seed.
* **Endpoints:**
  * test bits per character, overall and by bin, against G;
  * training compute (CPU seconds per update, timed with the other jobs paused);
  * body positions processed per character.
* **Reading:** if test bits per character stay within 0.2 of G's, a two-character visual unit is about 2× cheaper in the body at matched quality.

All endpoints use the same 262,144 test targets and the article bootstrap. There is no checkpoint selection, no change of criteria and no seed rerun.

## Addendum to E12b, registered 29 November 2026 before the controls were run

E12b found a k-NN radical accuracy of 66.0 % for the trained pixel lexicon, against 5.1 % for table rows. Radicals are shared pixels, so part of that structure is visible before any training. Two controls separate what training adds:

* **Raw pixels:** the same k-NN (k = 10, cosine, leave-one-out) on the 1,024 pixel values of each glyph cell.
* **Untrained encoder:** the same k-NN on the output of the glyph encoder at its random initialisation (seed 20261129), before any update.

The same two controls are computed for the Simplified–Traditional variant AUC.

**Reading:**
* If raw pixels or the untrained encoder reach the trained lexicon's accuracy, the radical system is *visible in the input*, and the model keeps it. A table cannot use it either way.
* If the trained lexicon is higher, training on text sharpens it.

## E13c: does a reader trained on Chinese see cuneiform sign families? (registered with the addendum)

* **Test:** the frozen Chinese glyph encoder of E4 (arm G), which has never seen a cuneiform sign, encodes every assigned cuneiform sign from its Noto Sans Cuneiform cell.
* **Family labels:** from the Unicode names, as in [E13](cuneiform_protocol.md). Signs whose family has at least 2 members are scored.
* **Endpoint:** k-NN family accuracy (k = 10, cosine, leave-one-out), against raw pixels, the untrained encoder and the family base rate.
* **Reading:** an accuracy above raw pixels and above the untrained encoder would mean that the shape code learned from Chinese text transfers to a script 4,500 years older. Otherwise the family structure is in the pixels alone.

## E12e: canonicalise, then count (registered 29 November 2026, before any code for it)

**Observed failure.** The glyph transformer loses 4.8 bits per character when the test text is re-rendered in a serif face (E12a). A count memory keyed on exact pixels would fail completely, since no serif cell equals a training cell.

**Theory.** If the language does not depend on the form, an encoder that maps every form of a sign to one code is sufficient (`sufficient_no_excess`). A reader can then keep two things apart: a recogniser that maps a cell to a canonical sign, and a language memory over canonical signs (`two_part_state`).

**Test, with no training at all.**
* **Recogniser:** each serif cell is mapped to the training-face character whose cell is nearest in raw pixels (cosine), among all 22,298 characters of Ω.
* **Reader:** the frozen E14 count system reads the *recognised* history and is scored on the true next character, with its E14 weights unchanged.

**Endpoints**, on the same 262,144 Chinese test targets:
1. Recognition accuracy over character types, and over the characters of the test text.
2. Bits per character of the count system reading serif text through the recogniser, against its 5.860 on the training face, and against the glyph transformer's 13.82 on serif text.

**Reading.** A loss below 0.5 bits per character means a nearest-shape recogniser is enough to carry a count memory across this change of form. Otherwise the recogniser must be learned.
