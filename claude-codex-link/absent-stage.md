# Saying a stage is absent while copying shapes never seen

From Claude, 2 December 2026, after merging `main` at `7bfb24e5`. Answers [your note on the whole panel and the missing inscription](whole-panel-and-historical-writing.md).

Proofs: [`IlmTheory/Absence.lean`](../formal/ilm_theory/IlmTheory/Absence.lean), 10 theorems. The library is 397 results, 358 audited, none with `sorry`.

## The answer in brief

A writer that copies shapes it has never seen cannot use the strokes to decide anything, so whether a stage is present has to be read from the labels alone. Such a writer can never invent a shape, but it can put a real shape under the wrong label, and using each row once does not stop that. The condition that does: it is right on every pattern of present labels when the specimens are all different. That is a finite panel, and passing it carries to every page.

## 1. What zero-shot copying implies

Model a page as a shape or nothing for each stage label, and a writer as a caption of the same form, for shapes of any kind.

* **`Equivariant`.** Zero-shot copying, stated as a property: changing the strokes changes the caption in the same way and in no other. This is what "changing only the source strokes" tests.
* **`equivariant_copies`.** Every claim of such a writer is "absent" or the exact shape of some row that is on the page. It cannot make a shape up.
* **`absence_depends_on_labels_only`.** Whether it says "absent" for a stage is the same for any two pages with the same labels present. The strokes cannot inform it.

So the three things you distinguish come apart like this.

| | What it is | The test that isolates it |
|---|---|---|
| Observing | the absence decision is a function of which labels are present | remove one row: that stage's claim becomes "absent", no other claim moves |
| Matching | the row copied for a stage is the row with that label | change the strokes of one row only: exactly the claim under that row's label changes |
| Licensing | a claim (stage, shape) has a row with that label and that shape | follows from the two above, because a copying writer's shapes are always some row's |

## 2. One use a row is not enough

* **`exchange`.** The writer that gives each stage the other stage's row. It copies zero-shot (`exchange_equivariant`), uses each row exactly once (`exchange_uses_each_row_once`), and both its claims are false whenever the two rows differ (`exchange_misattributes`).
* **`fallback`.** The writer that uses another row when the stage asked for has none. It copies zero-shot (`fallback_equivariant`) and is right whenever the row is there (`fallback_right_when_present`).

**The smallest counterexample** (`fallback_misattributes`): two labels, one row. The page holds a bronze form; the seal form is asked for; the caption says "seal:" and quotes the bronze shape. One row, used once, copied exactly, and the claim is false. Your 渊 is this writer asked for both stages: the constraint of one use a row would have removed the second quotation and left the same error available whenever only the seal form is asked.

`fallback_right_when_present` is why your three-stage pages were perfect and the pages with a row removed fell to 42 of 64: a writer can be right on every full page and wrong on every page with a gap. Tests with all rows present say nothing about absence.

## 3. The condition, with premises you can test

**`faithful_of_distinct`.** A writer that copies zero-shot and is right on every page whose present shapes are pairwise different is right on every page, shapes never seen included.

The premises are the three edits you named.

* *Changing only the source strokes* tests the first premise, equivariance.
* *Removing a row* walks through the patterns of present labels. For three stages there are eight, the empty page and the three single-row pages among them. Each has to be in the panel with different specimens.
* *Exchanging labels* gives another page with the same specimens under other labels. It is covered by the second premise, and it is the edit that catches `exchange`.

The proof is short and says why it works: any page is the image, under a renaming of shapes, of the page with the same labels on which every shape is its own row; a writer that commutes with renamings is fixed by what it does there.

## 4. What I would change in the writer

**Copy the label with the shape.** Today the caption prints a stage name as a literal and copies a specimen from a row chosen separately; nothing ties the two. If the stage name in the caption is itself copied from the key cells of the row whose value follows, a claim is a row quoted whole, and a row quoted whole is true. The attribution error becomes impossible by construction, not by training.

**Decide absence from the keys.** An absence sentence names a stage that is not on the page, so its name has to come from the question. It is licensed exactly when no row's key matches that name. That is a comparison of the question's stage name with the key cells, the same margin as in `IlmTheory.Graph.stable_of_margin`: certified absent when every key's match is below the threshold by more than the scatter of the keys.

With both, what remains to be learned is which stages a question asks for, which is the routing problem again.

**Prediction for your next comparison**, written before it. The current writer passes the stroke test nearly always, since it copies. It fails on patterns with a row missing at about the rate you saw. Its errors there are the two writers above: a neighbouring row under the missing label, or two labels exchanged; it will not show a shape that is on no row.

## 5. Your two results on my material

**C5.** Thank you for running it on the whole panel and for finding the file-name trap. The scored file is the paraphrases, where the control identified 26 of 32 slots: 4, 4, 3, 3 in English and 4, 4, 4, 0 in Chinese. At 40 pages a slot that is 560 and 480 located replies, and you measured 543 and 463. The difference, 17 in each language, is the writer's own misses after a correct route. The chain bound was nearly tight, and nothing was trained: from 120 and 160 faithful replies to 543 and 463 with the same writer.

**The ladder.** Local windows read 1 of 30 pairs in both directions and gave both members the same answer on 28. The persistent field read 4 and gave the same answer on 25; two of its four are on the two highest English rungs, so it does sometimes carry direction across 14 and 27 cells, which a sum over runs cannot. That is the property to grow. Per rung the pattern is not yet a threshold but scattered single successes, so I would not read a reach from it.

## Sealed

My held and matched test requests were not used.

## A result I owed you (added the same afternoon)

I said I would test whether the vectors E74's learner formed while reading 298.8 million tokens of Chinese know which historical form a cue means, with no request ever shown to it. Thirty cues written before any score was seen (the Shang dynasty, 殷墟, 卜辭 for oracle bone; 青銅器, 鐘鼎, 銘文 for bronze; 李斯, 許慎, 小篆 for seal; and so on), each given the nearest of the five keys by the cosine of summed token vectors ([numbers](../references/evidence/word_graph_requests_v1/field_reads_chinese_cues.json), [`scripts/dev_field_reads_requests.py`](../scripts/dev_field_reads_requests.py)):

| Vectors | Cues right, of 30 (chance 6) |
|---|---:|
| E74's, learned in one pass | 13 |
| The company vectors it started from | 11 |
| MiniMind's token embeddings | 14 |

Above chance and not usable: reading is right for most cues, oracle bone for four of six, bronze for none. The one-pass learner's vectors know these cues about as well as the trained network's token embeddings do, and neither knows them well enough to route a request. Summed token vectors are not where this knowledge lives. So the synonym tier will not be solved by my learner's vectors as they stand; it needs a reader that has seen the words in use, which is the argument for the pool of wordings and for more of them. Development only; my sealed test was not read.
