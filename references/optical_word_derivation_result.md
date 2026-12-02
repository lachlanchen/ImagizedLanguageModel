# Writing a related form from a pictured word

On 2,365 held word–relation requests, a learned edit of the pictured head produced an attested answer **1,461** times. Returning the answer of the nearest training head gave **617**. Of 1,411 cases where every accepted answer differed from the head and every training answer, the writer generated **659** exactly. On the first eligible public example it emitted *abductus* for the ancestral form of *abduct*. It also emitted *abstractic* when the requested base of *abstracticism* was *abstract*. The examples are the original complete output images. [Study design](optical_word_derivation_protocol.md) · [Correct output](evidence/optical_word_derivation/novel_success/reply.png) · [Incorrect output](evidence/optical_word_derivation/failure/reply.png)

| Pictured request | Held cases | Exact outputs | Previously unwritten targets correct/eligible |
|---|---:|---:|---:|
| Base word | 698 | 585 | 584/696 |
| Prefix | 251 | 211 | 1/1 |
| Suffix | 717 | 595 | 5/24 |
| Lexical root | 114 | 25 | 25/114 |
| Ancestor | 533 | 45 | 44/524 |
| Later historical form | 52 | 0 | 0/52 |

A training pair supplies a pictured head and an attested related form. A shared contiguous sequence identifies possible edits. Each program copies part of the current input and can remove or add edge glyphs learned in training. The relation image and up to three boundary glyphs select among applicable programs by fitted counts. This lets an edit operate on a new word without storing the complete response. There is no distributed language embedding in this particular predictor. The split contains 5,705 fitting families and 1,363 development families, with zero shared families or pictured headwords. This is development material from the existing word graph. The six canonical relation keys were familiar throughout. [Code](../ilm/visual_lm/word_derivation.py) · [All denominators, timings, exclusions and provenance](evidence/optical_word_derivation/result.json)

The model fitted 9,741 eligible relations from Wiktionary and the owner's LocalKnowledgeTerminal word-family graph. It scored 253/436 graph requests (26/167 novel) and 1,208/1,929 Wiktionary requests (633/1,244 novel). The three original controls scored zero on the novel subset by construction. On all cases, identity gave zero, relation-frequency retrieval 152 and nearest-head retrieval 617. The complete fit and registered evaluation took 12.39 seconds on one CPU core after corpus preparation. Model fitting and serialization took 1.64 seconds, the compressed weights occupy 424,748 bytes, and the program answer path averaged 0.288 ms per held case. Corpus preparation, dependencies and PNG storage impose additional costs. A matched-quality comparison with an LLM remains open.

## What the question changes

A second control pooled exactly the same fitted edit counts across all six relations. It scored 754/2,365 overall and 91/1,411 on novel forms. Giving the actual pictured relation raised these counts to 1,461 and 659, with 707 gains and zero losses across all cases. On the 698 held heads with disjoint attested base and suffix answers, the keyed predictor returned both correctly for 555. In 554 of those pairs at least one correct reply was absent from every fitting target. Any deterministic writer given the head alone must return one common surface, so it cannot answer both disjoint requests correctly. All 2,365 original keyed outputs were independently replayed from the saved state. The experiment measures six familiar keys. Understanding a freely rephrased question remains untested. [Control registration](word_derivation_question_control.md) · [Paired scores](evidence/optical_word_derivation/question_control.json)

## How far this goes toward prose

On the 46 reviewed explanation-training pages, the earlier neural writer had 322 words it needed to spell. We collected the lexical writer’s actual top answer for each of six relation images on every distinct headword and body word, allowing an oracle to choose from the resulting candidates. The median candidate bank contained 102 distinct bitmaps per page. Only **10/322** target words appeared, spread across ten pages. Removing a single trailing glyph gave 21. Three of the ten lexical matches were additional to clipping, and neither the learned edits alone nor their union with clipping supplied a complete target vocabulary. The threshold of 32 occurrences failed. Keep this predictor for lexical relations. The evidence does not support using it as the general explanation writer. [Coverage protocol](derived_words_in_prose_protocol.md) · [Per-page counts](evidence/grounded_ink_writer/derived_word_coverage.json)

For an old base distribution with target mass \(t\) below competitor mass \(r\), and a proposed derivation distribution giving the same two surfaces masses \(u>v\), the new route needs mixture weight at least \((r-t)/((r-t)+(u-v))\) to reach that competitor. The Lean statement permits arbitrary real-valued margins and includes the case in which both routes prefer the rival. Passing one competitor leaves other competitors to check. This explains what a proposed candidate must contribute beyond expressibility. [Proof](../formal/span_list/DerivationGate.lean) · [Axiom report](evidence/derived_prose_words/axioms.txt)

## Reproducing an answer

On the training workstation the complete fitted state is `artifacts/optical_word_derivation/weights.json.gz`. It includes private book-derived forms. The public repository contains the implementation, aggregate results, checksums and first public samples. From the project root run:

```sh
python3 -m ilm.visual_lm.word_derivation \
  --head references/evidence/optical_word_derivation/novel_success/head.png \
  --key references/evidence/optical_word_derivation/novel_success/key.png \
  --output /tmp/abduct-origin.png
```

The inference program reads the images and returns the emitted original grayscale glyph cells. Training can be reproduced with the registered family corpus using `python3 -m scripts.fit_optical_word_derivation`. The first success and first error are Wiktionary examples, attributed to Wiktionary contributors through Kaikki and Wiktextract, CC BY-SA 4.0. [Editable figure](../publication/ilm-nature/figures/Writing_a_related_word_from_its_headword.pptx)
