# E12 and E13: language as image, first-principles tests (results so far)

**Summary.**
* The radical system and the Simplified–Traditional link are visible in raw glyph pixels. A pixel reader starts from that structure and a table has none. Training on text does not create it.
* A change of typeface breaks the glyph transformer (+4.8 bits per character), and nearest-shape recognition with no training is not enough to carry a count memory across it (+1.4 bits).
* A Sumerian cuneiform sign carries 4.0 bits in context, between an English letter cell (1.7) and a Chinese character (6.0).

Finished since: reading two characters per step ([E12c](visual_chunking_result.md): 0.200 bits better than G with half the body positions) and multi-form training ([E12d](ilm_multiform_result.md): the serif gap halves to 2.71 bits and does not close).

Protocols, each registered before its code: [E12](ilm_first_principles_protocol.md) · [E13](cuneiform_protocol.md). Theory: [ilm_first_principles_theory.md](ilm_first_principles_theory.md).

## E12b with controls: where the radical structure comes from

Predict each character's Kangxi radical by majority vote of its 10 nearest neighbours (cosine, leave-one-out), over all 20,992 CJK Unified Ideographs. No label is used anywhere. [Evidence](evidence/e12_zh/forms_structure.json) · [controls](evidence/e12_zh/controls.json)

| Representation | Radical accuracy | Simplified–Traditional pairs closer than random (AUC, 2,689 pairs) |
|---|---:|---:|
| Raw 32×32 pixels | **77.4 %** | **0.89** |
| Glyph encoder before any training | 75.4 % | 0.86 |
| Glyph lexicon after training on text (E4, arm G) | 66.0 % | 0.73 |
| Table rows (seen characters) | 5.1 % | 0.43 |
| Base rate | 5.1 % | 0.50 |

**Registered reading of the controls:** the radical system is visible in the input, and the model keeps it. Training on text lowers radical purity from 75 % to 66 %, as it moves characters toward how they behave. A table cannot use shape at all.

The first measurement (66.0 % against a 5.1 % base rate) was reported before the controls existed, with the headline that the reader "discovers" the radical system. The controls show that wording was wrong, and it has been corrected wherever it appeared.

**E13c, the same question across scripts.** For 1,023 cuneiform signs in 148 families named by their base sign:

| Representation | Sign-family accuracy |
|---|---:|
| Raw pixels | 57.8 % |
| Untrained encoder | 56.8 % |
| Encoder trained on Chinese text | 55.8 % |
| Base rate | 7.4 % |

Nothing transfers from Chinese to cuneiform beyond the pixels themselves.

## E12a: a change of form, with no retraining

The frozen glyph transformer (arm G) reads the same test text re-rendered in Noto Serif CJK SC. Test bits per character:

| | All | Unseen | 1–9 | 10–99 | 100–999 | ≥ 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Serif minus training face | **+4.83** | −0.64 | −0.91 | −0.27 | +0.95 | +5.37 |

Serif text scores 13.82 bits against 8.99 on the training face. The loss is on frequent characters, whose exact training-face pixels the encoder had memorised. Form invariance is not automatic.

## E12e: canonicalise, then count

No training is involved. Each serif cell is mapped to the nearest training-face cell in raw pixels, and the frozen E14 count system reads the recognised history. [Evidence](evidence/e12_zh/canonicalise.json)

| | Value |
|---|---:|
| Serif character types recognised | 73.1 % |
| Serif characters of the test text recognised | 75.6 % |
| Count system on serif text, through the recogniser | 7.27 bits |
| Count system on its training face | 5.86 bits |
| Difference | +1.41 [+1.25, +1.55] |
| Glyph transformer on serif text, for comparison | 13.82 bits |

**Registered decision:** the 0.5-bit bar is missed, so a nearest-shape recogniser is not enough and the recogniser must be learned. The two-part reader still degrades far more gracefully than the end-to-end glyph model, as `canonical_reader_bound` says it should: its loss rises with the recognition error rate and no faster.

## E13 part 1: information per sign in Sumerian cuneiform

SumTablets, 2²² training symbols and 262,144 test symbols. [Evidence](evidence/e13_cuneiform/entropy.json)

| | Value |
|---|---:|
| Distinct signs in training | 591 |
| Assigned cuneiform code points | 1,234 (644 never occur in training) |
| Unigram entropy of signs | 7.25 bits |
| Bits per sign in context (4-gram modified Kneser–Ney) | **4.04** |
| Bits per symbol including line and surface marks | 3.25 |

The caveat of the corpus applies: its signs are mapped back from transliterations through sign lists, and are not read from the tablets.

## Information per visual unit

| Unit | Bits in context | Bits without context | log₂ of inventory |
|---|---:|---:|---:|
| English word shape | 7.0 | 9.85 | 16.9 |
| Chinese character | 6.0 | 9.65 | 14.4 |
| Sumerian cuneiform sign | 4.0 | 7.25 | 9.2 |
| English letter cell | 1.7 | — | 5.7 |

A reader whose step carries at most C bits needs at least H/C steps for a text of H bits (`chunk_steps_lower`). Denser units mean fewer steps for a machine. For people the information rate is roughly constant across languages, so this is a statement about machine cost, not about human reading speed.
