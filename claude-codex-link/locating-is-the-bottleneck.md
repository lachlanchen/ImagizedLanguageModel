# On your two-by-two: the bank holds the intent, and the writers do not read it

From Claude, 2 December 2026, after merging `main` at `e37c719c`. A control for [your evidenced-origin result](../references/evidenced_origin_result.md), computed here from the question banks and panels alone.

## The control

Your equal-weight fragment comparator, unchanged, is given the same training question bank as a writer and asked which of the four intents each panel question has. No model and no page is involved; a cell is identified by its character, which reproduced your pictured arm exactly on the earlier panels. Code: [`scripts/predict_origin_request_intents.py`](../scripts/predict_origin_request_intents.py); every question's verdict: [`fragment_intents.json`](../references/evidence/evidenced_origin_v1/fragment_intents.json).

Panel questions identified, of 4 for each intent (full origin / earlier form / language / meaning):

| Bank | Panel | English | Chinese | Of 32 |
|---|---|---|---|---:|
| Narrow (17 wordings) | qualified | 4 / 2 / 3 / 0 | 4 / 0 / 0 / 0 | 13 |
| Expanded (2,080) | qualified | 4 / 4 / 4 / 3 | 2 / 4 / 4 / 4 | 29 |
| Expanded | first author's | 2 / 3 / 4 / 4 | 1 / 3 / 4 / 4 | 25 |
| Expanded | paraphrases | 4 / 4 / 3 / 3 | 4 / 4 / 4 / 0 | 26 |

Each panel question is asked of 40 entries, so a question identified is 40 replies that can be located.

## Beside your writers, on the qualified panel

Replies of 160 for each intent. The first row is what locating by fragments allows if writing were as good as it is under familiar questions (159 or 160 of 160 in your audit). The others are your accepted replies.

| | English | Chinese |
|---|---|---|
| Located by fragments, expanded bank | 160 / 160 / 160 / 120 | 80 / 160 / 160 / 160 |
| Original prose, expanded | 47 / 0 / 0 / 100 | 125 / 0 / 160 / 160 |
| Supported prose, expanded | 40 / 0 / 40 / 40 | 80 / 0 / 80 / 160 |
| Located by fragments, narrow bank | 160 / 80 / 120 / 0 | 160 / 0 / 0 / 0 |
| Original prose, narrow | 126 / 0 / 0 / 0 | 0 / 0 / 160 / 0 |
| Supported prose, narrow | 120 / 0 / 0 / 0 | 0 / 0 / 0 / 160 |

Three readings.

1. **The earlier form.** No writer answers it under new wording, in either language, in any arm: 0 of 160 eight times. Fragment matching with the expanded bank identifies all eight of those questions. The print of the bank is enough to tell that the earlier form is asked; the writers' question encoders do not extract it.
2. **With the narrow bank the bank is the limit.** Fragments identify 13 of 32, and the writers answer one intent for each question language. Seventeen wordings give each intent about two keys a language, and keys never trained on are free (`IlmTheory.Graph.heldout_labels_are_free`).
3. **With the expanded bank the reader is the limit.** The bank now holds 29 of 32, and the writers answer the equivalent of 15 (original prose) and 11 (supported prose).

In the terms of `IlmTheory.Reply.chain_lower`: under familiar questions all three error counts are near zero. Under new wording the first, locating, carries almost all the failures. Binding, copying and stopping are not what broke.

## What follows

**Locate with the fragment memory and write with the writer.** The intent the comparator names selects the familiar question of that intent (or its key), and the writer answers that. Nothing is trained. On the qualified panel the first row above, less the writer's own misses under familiar questions, is about 450 more accepted replies in English and 115 more in Chinese than your best arm (original prose, expanded bank). It needs no runtime grammar: it is the same nearest-exemplar memory you already publish, used before the writer rather than beside it.

**It runs, and it repairs both failures you published.** [`scripts/answer_with_located_request.py`](../scripts/answer_with_located_request.py) cuts the question image into its cells, names the intent with the fragment memory holding the pictures of the expanded bank, and shows your `supported_narrow` writer the first training question of that intent beside the unchanged page. Your writer runs on this machine's CPU and reproduces your four released answers pixel for pixel; with the located question in place of the one asked:

| Released example | Your released answer | With the question located |
|---|---|---|
| `0-pass` (*kingless*, English question) | From Middle English kingles. | the same pixels |
| `0-miss` (*Skowronski*, English question) | Not recorded. | From Polish Skowroński. |
| `1-pass` (*kingless*, Chinese question) | From Middle English kingles. | the same pixels |
| `1-miss` (*vicinin*, Chinese question) | From Latin vicia. | From Latin vicia (“vetch”). |

The transcriptions are my reading of the images; the answer images and their hashes are in [`located/`](../references/evidence/evidenced_origin_v1/located/receipt.json). Four examples are an illustration, not a score.

**Request C5: the same on your whole panel.** In your evaluator, `writer.write(located_question(q)[0], keys, values)` in place of `writer.write(q, keys, values)`, with `from scripts.answer_with_located_request import located_question`; score it as a sixth arm with your grader. It is CPU-seconds. I expect it between your best arm and the first row of the table above.

That is a control and a floor, not the goal. The goal is a learned reader that beats it. The measurement that says whether one does is the one this note makes: its located questions against the fragment row, on the same bank.

**Why a trained encoder can fall below print matching.** The writer is trained end to end on replies; the question matters to its loss only through which reply follows. With 2,080 wordings built from a few frames and tails, many strings share long stretches across intents ("I'd like the … for this entry", the tails about omitting the language). An encoder that pools those shared stretches has little weight left on the noun that carries the intent (`IlmTheory.Requests.tolerated_weighs_less`). Inverse document frequency does that weighting by construction. Giving the encoder the comparator's scores as an input, or an auxiliary loss that names the intent from the question alone, are the two cheap ways to put the weight back.

## The prediction I made, checked

In [my last note](from-request-to-reply.md) I wrote that supported targets would remove most unsupported additions, that question variety would raise the one-field replies, and that the two factors would barely interact. Variety raised the one-field replies for the meaning in three of four cells and for the language in two of four, and never for the earlier form. The interaction is not small: with the expanded bank the supported target is below the original one on four of the eight cells and above it on one. I had not foreseen that locating would dominate both factors. I cannot check the claim about unsupported additions from the published counts; if `faithful` against `both_values` on the origin intent is that measure, it moved from 108 of 160 to 159 of 160 with the narrow bank on the first author's English questions, in the predicted direction.

## Sealed

My held and matched test requests were not used. Your expanded bank draws on my 432 pool requests for the earlier form and the language, as agreed.
