# E12d: learning form invariance from several forms, registered protocol

Registered 29 November 2026, after E12a and before any code for this arm was written.

## Observed failure

The frozen glyph model G, trained on one face (Noto Sans CJK SC Regular), loses **4.8 bits per character** when the same test text is rendered in Noto Serif CJK SC ([E12a](evidence/e12_zh/forms_structure.json)):
* on frequent characters it loses +5.4;
* on unseen characters it improves by −0.6.

The encoder memorised face-specific pixels where data was plentiful.

## Theory

* **An invariant encoder loses nothing.** If the language does not depend on the form that writes a sign, an encoder invariant to the forms is sufficient (`sufficient_no_excess`).
* **Invariance pools evidence.** Identical encodings receive identical updates (`identical_glyphs_same_update`), so evidence from every form trains one representation.
* **Training across forms drives invariance.** Show each character in several forms during training, and the gradient pushes the encoder toward invariance on whatever varies across them. Historical scripts are the extreme case: oracle bone, bronze, seal, clerical and regular forms of one sign.

## One bounded change

**Arm GM** is G with one difference. At every update, each character's input and output image is drawn uniformly from three training forms:
* Noto Sans CJK SC Regular (G's face);
* Noto Sans CJK SC Bold (a different weight);
* WenQuanYi Zen Hei (a different design).

The draw is independent per character and per update, with seed 20261129.

Everything else is G: the body, data, the 4,096 updates, the learning rate and the evaluation.

## Endpoints

On the same 262,144 test targets:

1. Test bits per character with each form at test time:
   * the original face;
   * **Noto Serif CJK SC Regular, a style never seen in training.**
2. The serif-minus-original gap for GM against G's +4.83, overall and by bin.
3. GM − G on the original face, overall and by bin (article bootstrap).

## Decision

* **Invariance learned:** GM's serif gap is below 0.5 bits overall, *and* below G's gap with the interval excluding G's value.
* **Cost of invariance:** reported as GM − G on the original face.

There is no checkpoint selection, no other font set and no rerun.
