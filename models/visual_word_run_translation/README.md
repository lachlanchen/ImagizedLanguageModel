# Translating pictured Chinese with a masked English word canvas

The writer accepts a native grayscale Chinese strip and emits a grayscale English strip. It first predicts how many English words to write. It then predicts word images and the white cells that precede them. Four passes commit the most confident proposals first and allow later proposals to see the committed words on either side. The one-pass setting uses the same weights and takes all the initial proposals.

```sh
python -m scripts.write_visual_word_run_translation \
    --source source.png --output answer.png --trace decisions.json --passes 4
```

Use a PNG 32 pixels high with 32 pixels per source cell, dark ink on white. The trace retains the proposed word and gap at every position, which positions were masked, their log confidences and which positions became fixed on each pass. The first-pass proposals are available even if the four-pass answer ultimately ends early. [Training and inference protocol](../../references/visual_word_run_translation_protocol.md) · [CPU interface](../../scripts/write_visual_word_run_translation.py)

The two author-selected 言 examples show the original source strips and all six answers with their complete traces. Both checkpoints reproduced the images and traces in isolated CPU deployments. [Original examples and deployment sizes](examples/yan/README.md)

## What the word images represent

A prototype stores the entire original nonwhite run of English glyphs, including punctuation and case. The model scores it using both a trainable word vector and a shared projection of its spelling image. The shared features encode the first and last glyph, two means that weight glyphs by position, adjacent pairs of optical tile identities and run length. The model restores and continues training the Chinese encoder of the genuine bilingual student. Both the word decoder and the English spelling projection start from newly initialized parameters. [Runtime](../../ilm/visual_lm/word_run_translation.py) · [Chinese encoder](../visual_translation_writer/README.md)

Each predicted gap is a count of native white tiles. It is drawn before the associated word or EOS, including any final whitespace. EOS marks a model-selected end. The trace reports `no_eos` if the predicted canvas runs out and `cap` on the first excess cell beyond 192. A free answer can end before the last slot. Adjacent slots with a zero gap can also fuse into a native word that is absent from the prototype table.

For the matched control, load `models/visual_word_run_translation_permuted` with the same CLI. Each word keeps its trainable identity and real output pixels but receives the fixed spelling features of a different word. EOS keeps its original features. The donor permutation and terminal hashes are recorded. [Matched control](../visual_word_run_translation_permuted/README.md) · [Control protocol](../../references/visual_word_run_spelling_control_protocol.md)

## Training exposure

Each fit contains 9,807,927 trainable parameters and uses all 59,898 original FIT pairs. Native word and whitespace addresses reconstruct every training target byte for byte. The inventory contains 25,871 complete nonwhite word images plus EOS. The longest FIT target has 36 words. The largest observed gap is one white cell. Each of the two fits takes 11,232 updates across 12 full passes. This yields 718,776 Chinese-conditioned length decisions and 3,846,539 masked word/EOS decisions, each paired with a masked gap decision. Of those word decisions, 560,579 target EOS.

| FIT domain | Original rows | Distinct word images within domain | Word occurrences per pass | Masked slot decisions across 12 passes |
| --- | ---: | ---: | ---: | ---: |
| Tatoeba | 31,181 | 13,000 | 191,132 | 2,060,619 |
| Kaikki | 28,717 | 18,876 | 163,042 | 1,785,920 |

Each row's original duplicate-source weight enters the training objective. The table counts physical presentations before weighting. The two domain inventories overlap. [Class counts and lengths](fit_inventory.json.gz) · [Genuine fit](fit.json) · [Paired accounting](comparison.json)

The genuine and permuted optimization loops took 214.9 and 199.2 seconds, respectively, on one RTX 4090 D. All 25,871 non-EOS words received numerically different spelling features in the control. The complete feature-row multiset and initial trainable tensors matched between fits. Paired ledgers verified identical examples and hidden positions at all 11,232 updates. A fresh CPU process reproduced each terminal writer’s one-pass and four-pass image and full trace on the first FIT example. [Native input](fit_replay/source.png) · [Genuine initial proposals](fit_replay/pass1.json) · [Genuine four-pass image](fit_replay/pass4.png)

## Supplied English candidates

`WordRunTranslator.score_target(source_png, target_png)` evaluates a supplied English image on an all-masked canvas at the candidate's length. Its finite `score` averages the length, word/EOS and whitespace log probabilities over their individual decisions. Each categorical head reserves probability 1/1024 for its pooled unknown event. Distinct unknown spellings share that probability. The result also reports the positions of missing prototypes, unsupported gaps, length availability and the physical cap. The strict score is negative infinity when that canonical representation is unavailable. This diagnoses the canonical decomposition; alternative decompositions and early EOS can still produce the same visible strip.
