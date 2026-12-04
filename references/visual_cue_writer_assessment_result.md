# Do genuine training cues improve free English definitions?

**Neither cue-trained writer produced a complete, supported definition on the 64 reserved usages.** Complete-gloss retrieval earned three. Exchanging the usage or restoring the original free writer also gave zero. Both masked reviewers independently credited the same three replies. The primary ballot gave the authentic-cue writer zero gains and three losses against retrieval and no gains against either required cue control. The registered development gate failed. The separate test split stayed sealed. [Decision rule](visual_cue_writer_assessment_protocol.md) · [Signed result](evidence/visual_cue_assessment/result.json)

## Masked meanings

| Answer on 64 usages | Whole, primary / second reader | Both usages whole / 32 heads, either reader | Grammatical, primary / second | At least a partial cue, primary / second | Whole with TRAIN wording, either reader |
|---|---:|---:|---:|---:|---:|
| Authentic-cue writer | 0 / 0 | 0 | 18 / 19 | 3 / 5 | 0 |
| Swapped-cue writer | 0 / 0 | 0 | 20 / 20 | 2 / 2 | 0 |
| Complete-gloss retrieval | 3 / 3 | 0 | 64 / 64 | 24 / 19 | 3 |
| Prior neural writer | 0 / 0 | 0 | 4 / 4 | 0 / 1 | 0 |
| Authentic-cue answer from the other usage | 0 / 0 | 0 | 18 / 19 | 3 / 3 | 0 |

The authentic writer's paired whole-credit difference from retrieval was −4.69 percentage points (95% whole-headword bootstrap interval −10.94 to 0). It tied the matched fit, input exchange and prior writer on every usage. Both-usage head gains and losses were zero against each comparator. None of the three credited retrieval definitions equalled its attached gloss exactly. All three were complete glosses from training. The primary reviewer found a plausible but unresolved sense on one authentic reply and a partial cue on three. The descriptive reviewer recorded three plausible senses and five partial cues. Neither credited a complete visible gloss, even before requiring EOS. [Primary judgments](evidence/visual_cue_assessment/review/primary/joined.json) · [Second judgments](evidence/visual_cue_assessment/review/secondary/joined.json)

The reviewers agreed on whole meanings for 315/315 distinct visible cards (Cohen’s κ = 1.00). Agreement was 289/315 on the four-way fidelity judgment (κ = 0.835) and 307/315 on the presence of a partial cue (κ = 0.857). The primary reviewer had graded the preceding Kaikki panels on other headwords. The second reviewer had seen the project background and disclosed varying familiarity with regional Chinese expressions. Both worked from their own masked packets, with no offered definitions, gold attachments, identities of the writers or other ballot. They are model reviewers. Agreement between these two readings supplies no independent human validation. [Primary ballot](evidence/visual_cue_assessment/review/primary/ballot.json) · [Second ballot](evidence/visual_cue_assessment/review/secondary/ballot.json)

## First paired loss

For 炭 in **笨炭**, both reviewers accepted the retriever’s “suffix denoting ‘person of certain characteristics’, usually with a pejorative tone.” It explains how the compound can refer disparagingly to a foolish person. The authentic-cue writer emitted “to be flow for flam (a for mane)”. Neither reviewer found the suffix sense in it. These readings use the English interpretation of visually identical Latin and Cyrillic characters where applicable.

This was the first registered loss against retrieval in source order. There was no gain against retrieval, and no gain or loss against the matched writer. The archive contains both Chinese usages of the selected headword and all ten answer PNGs. The loss is the first usage in the `first_loss_vs_retrieval` directory. Its `case.json` identifies the original hashes. [Original head, usages and answers](evidence/visual_cue_assessment/specimens.zip)

## Complete wording on all development examples

The authentic-cue and swapped-cue writers each reproduced **0 of 408** complete attached English definitions. Whole-gloss retrieval reproduced five. No arm reproduced both attached definitions for a headword. An independent recount assembled each target from its original glyph cells and checked every answer against the native pixels and its termination record. All 2,040 responses and 1,685 distinct archived PNGs passed authentication. [Frozen native responses](evidence/visual_cue_writer/) · [Exact scores](evidence/visual_cue_assessment/exact.json) · [Per-source ledger](evidence/visual_cue_assessment/exact.jsonl.gz)

| Answer on 408 usages | Exact | EOS / cap | Distinct answer images | Verbatim training glosses | Length in cells, min / median / max |
|---|---:|---:|---:|---:|---:|
| Authentic-cue writer | 0 | 358 / 50 | 356 | 64 | 3 / 23 / 192 |
| Swapped-cue writer | 0 | 333 / 75 | 289 | 67 | 4 / 22 / 192 |
| Complete-gloss retrieval | 5 | 408 / 0 | 312 | 408 | 2 / 25 / 130 |
| Prior neural writer | 0 | 309 / 99 | 142 | 0 | 7 / 23 / 192 |
| Authentic-cue answer from the other usage | 0 | 358 / 50 | 356 | 64 | 3 / 23 / 192 |

Training with exchanged cues and exchanging the input answer two different questions. The first changes the supervised association during fitting and evaluates the original usage. The second preserves the authentic-cue fit and substitutes its already frozen answer to the other usage of the same headword. All five arms answered without supplied English options, and none returned a blank. The authentic-cue writer returned a different answer image from the swapped-cue fit on 400/408 usages. Image changes and lower cap counts alone do not establish improved meaning. [Model protocol](visual_cue_writer_protocol.md)

## Reservation and review

The 32 heads came from the 156 outside the two previous 24-head meaning panels. Their hash order and Chinese-only input images were bound before fitting. The full 204-head population had already been studied for development. None of the 32 reserved headwords or 64 complete usages was a repeated training headword or complete training example, respectively. Twenty-six headword strings occurred within other training usages. Three headwords and nine usages contained at least one glyph absent from the Chinese training inputs. Ten of the 64 attached definitions repeated a complete training gloss. These exposure counts apply to this training corpus. [Reservation receipt](evidence/visual_cue_assessment/reservation.json) · [Corpus and attribution](kaikki_chinese_senses_result.md) · [Prior exposure ledger](evidence/visual_usage_assessment/scores.jsonl.gz)

Two model reviewers received independently shuffled and separately identified packets. Each contained 315 distinct visible cards covering 320 arm instances on the same 64 usages. A card showed only one Chinese headword, its usage and an anonymous English reply. Identical reply images for the same usage received the same judgment. Both reviewers supplied a Chinese account of the sense and a source cue when available. The registered decision uses the primary ballot; the other is descriptive. Whole credit requires a supported, specific and complete grammatical gloss, no unsupported addition, a nonblank image and an actual end event. A partial word match alone earns no whole credit. [Preregistered rule](visual_cue_writer_assessment_protocol.md)
