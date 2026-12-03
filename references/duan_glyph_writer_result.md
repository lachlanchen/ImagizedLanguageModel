# The pictured lemma improved prediction over an exchanged lemma, but the corpus model used fewer bits

The writer generated a commentary for every one of **1,157 pictured clauses** from 409 held-out headwords. With the original lemma it used **66.158 bits per reference event**, compared with **66.763** after exchanging the lemma and **65.414** using corpus counts alone. The registered likelihood criterion required an advantage over both controls on the corpus and when giving headwords equal weight. It failed. All three writers reproduced **zero complete notes on 999 clauses** with a retained reference. [Registration](duan_glyph_writer_protocol.md) · [Per-note likelihoods and generation records](evidence/duan_glyph_writer/score.json)

## Prediction with the true preceding glyphs

The reference bank contains 1,000 note links. Each score includes every glyph in a note and one end-of-sequence (EOS) event. There were 41,959 events altogether. Lower values indicate better predictions. Each headword mean gives equal weight to the 409 within-headword rates.

| Bits per event | Original lemma | Corpus only | Exchanged lemma |
|---|---:|---:|---:|
| All events, pooled | 66.158 | 65.414 | 66.763 |
| All events, equal headword weight | 74.173 | 73.545 | 74.906 |
| 40,217 occurrences of seen glyphs | 8.814 | 8.037 | 9.445 |
| 742 occurrences of unseen glyphs | 3,260.618 | 3,260.618 | 3,260.618 |
| 1,000 EOS events | 2.069 | 2.121 | 2.091 |

The original lemma saved 0.605 bits per event over exchange and cost 0.743 relative to the corpus model. Across equally weighted headwords the corresponding differences were 0.733 saved and 0.628 extra. The original lemma beat exchange on 372 headwords and beat the corpus model on 31. Supplying local counts helped locate some appropriate continuations, but assigning them this much weight worsened prediction against the global baseline.

There were 338 distinct reference glyph images absent from the training-note inventory. The model assigns such a tile its full physical image probability, normalized over all nonempty unseen tiles. The 742 occurrences accounted for 2,419,378.6 bits in each arm, about 87% of the original-lemma total. This cost depends strongly on the independent-byte escape distribution. The identical escape costs cancel in paired comparisons. [Normalized probability model](../ilm/visual_lm/duan_writer.py) · [Scores by event category](evidence/duan_glyph_writer/score.json)

## Autonomous writing and stopping

Each writer began with two start symbols. At each step it chose a glyph or EOS using only the preceding output and the permitted conditioning input. Answer files contain the actual emitted pixels. A capped sequence received no credit for complete reproduction. The 158 clauses with no retained note remain in the generation denominator.

| Measure | Original lemma | Corpus only | Exchanged lemma |
|---|---:|---:|---:|
| Generated clauses | 1,157 | 1,157 | 1,157 |
| Actual EOS | 1,138 | 1,157 | 1,138 |
| Reached the 256-glyph cap | 19 | 0 | 19 |
| Empty outputs | 0 | 0 | 0 |
| Distinct answer PNGs | 554 | 1 | 554 |
| Median emitted glyphs | 5 | 9 | 5 |
| Mean emitted glyphs | 10.00 | 9.00 | 10.00 |
| Complete exact matches / 999 referenced clauses | 0 | 0 | 0 |

The within-entry exchange permutes the original lemma images. It changed the answer on 1,132 of 1,157 positions while preserving the collection of possible outputs. The corpus-only writer produced the same nine-glyph answer on every clause. Training counts can repeat historical language verbatim. The original-lemma output matched the pictured wording of a complete training note at 99 positions. Agreement with Duan's held wording, grammatical readability and a supported explanation of a particular lemma are separate endpoints. [All original PNGs](evidence/duan_glyph_writer/pixels.zip) · [Clause-to-image ledger](evidence/duan_glyph_writer/emissions.json)

## Corpus, fit and verification

The source is the CJKVI digital transcription of Xu Shen's *Shuowen Jiezi* and Duan Yucai's 1815 commentary, prepared in Noto Sans CJK TC. The prior reader’s bank screened rendering failures, ambiguous links and cross-split notes and grouped the split by headword. Formulae and some lemma images recur across entries. The fit used 4,021 entries from 4,018 training headwords, comprising 9,710 note links, 370,923 target glyph occurrences, 8,537 distinct target tiles and 9,186 distinct pictured lemmata with retained training notes. Of 1,144 distinct held lemma images, 84 occurred among those 9,186 training inputs. The previously examined 言 remained outside this comparison. [Bank preparation and exclusions](evidence/duan_commentary/preparation.json) · [Corpus attribution](../datasets/ilm_etym/README.md)

The source adapter decoded only the clause portion of held source records and retained only the tiles those clauses addressed. The runner restored the saved state and executed all 3,471 greedy outputs through the PNG interface before publishing the freeze. An independent cell decoder checked source and donor identity, every recorded output sequence and every addressed PNG before the reference join. The likelihood calculation subsequently used actual preceding reference glyphs. One CPU core took 0.36 seconds for training input preparation, 1.90 seconds for fitting and checkpoint writing, and 37.64 seconds for generation and archive writing. Peak resident memory was 803,620 KiB. The prior bank preparation and post-freeze scoring are separate costs. [Fit receipt](../models/duan_glyph_writer/fit.json) · [Emission freeze](evidence/duan_glyph_writer/freeze.json) · [Checkpoint and PNG command](../models/duan_glyph_writer/README.md)

The source-only sampling rule selected 24 distinct headwords before reference joining. The masked packet includes all 72 outputs, even where arms produced identical images. Twenty sampled clauses have a retained authentic note and four lack one. Character readbacks were checked against the original tiles. The separate reader receives the lemma, available authentic notes, anonymous answer and native PNGs. [Masked packet](evidence/duan_glyph_writer/blind/packet.json) · [Native review images](evidence/duan_glyph_writer/blind/images.zip)

Reproduce the numerical score from the public freeze and trained state with the following command.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0 python3 -m scripts.score_duan_glyph_writer --emission-dir references/evidence/duan_glyph_writer --freeze-sha256 45b8c339219a2b316aeebb512496496dba2f65a2bb64228a8f3338623f609af4
```
