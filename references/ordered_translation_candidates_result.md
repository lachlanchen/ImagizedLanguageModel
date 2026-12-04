# Counted English continuations improve block scores but lose the opening

The counted decoder gave the authentic next block higher probability overall when supplied with the correct English prefix. In free writing it matched **0/64 complete FIT translations**, tied with the original neural writer and the counts-only control. It produced an empty answer on **42/64** sources. The frozen network had trained on these queries. Their components and duplicate full Chinese or English images were excluded from the count bank. [Prospective rules](ordered_translation_candidates_protocol.md) · [Original output PNGs](evidence/ordered_translation_candidates/pixels.zip)

| Measure | Neural | Chinese predictor with counts | Counts only |
| --- | ---: | ---: | ---: |
| Correct opening block, out of 64 | 22 | 12 | 0 |
| Opening loss, nats per block | 5.631 | 6.317 | 13.048 |
| Correct blocks with true English history, out of 578 | 75 | 119 | 93 |
| Loss with true history, nats per block | 9.250 | 7.271 | 8.130 |
| Loss with true history, nats per glyph or EOS | 2.425 | 1.906 | 2.131 |
| Free answers ending at EOS, out of 64 | 59 | 64 | 64 |
| Empty free answers | 0 | 42 | 0 |
| Distinct free answers | 64 | 22 | 1 |

The 32 Tatoeba and 32 Kaikki queries left 52,762 of 59,898 FIT rows for counting. The exclusions removed 7,136 rows. The bank contained 449,368 aligned block occurrences. At most 64 complete continuations were retained per physical suffix. The authentic path was among them on 18/64 openings and 307/578 blocks overall. With four preceding cells available it was present on 278/493 blocks. Two-cell backoff covered 11/21, and the unconditional list covered the 18 openings. No query had every authentic block shortlisted. All three laws could nevertheless emit every target through their full-alphabet probabilities. [Case and block ledger](evidence/ordered_translation_candidates/cases.jsonl.gz) · [Exclusions, probabilities and resource receipt](evidence/ordered_translation_candidates/result.json)

All 64 complete wording comparisons were common misses, against both controls. The first gain and loss with the correct English history occurred on the same query, `tatoeba/1468`. At the opening the original writer produced the correct `We w`, and the joined law chose `to s`. At the third block, after the supplied prefix `We went `, the joined law chose the correct `to t` and the neural writer chose `to c`. The joined writer never reached that prefix in free generation. The specimen contains the original free answer strips and separate renderings of the recorded conditional block choices. [Source, target, free outputs and both block transitions](evidence/ordered_translation_candidates/first_block_transitions.zip)

The comparison used the same left-to-right conditional greedy decisions across all three normalized laws. The base replay matched the ordinary neural runtime in native pixels, stop and length for every query. The count list used the unconditional distribution at each opening. Giving likely counted paths three quarters of the mass degraded that opening and often favored immediate EOS. The authentic-prefix gain did not carry through to complete wording, so this configuration gives no FIT evidence for advancing to an independent meaning test. All measurements used one CPU core. The measured run took 9.93 seconds of wall time and 9.93 CPU seconds, with 763 MiB peak process RSS. [Native recount](evidence/ordered_translation_candidates/recount.json) · [Scorer](../scripts/evaluate_ordered_translation_candidates.py)
