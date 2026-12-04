# Can broader dictionary training produce a supported English definition?

The broad writer stopped on 368 of 408 Chinese usages, 50 more than the matched writer trained by repeating the smaller dictionary. On the 64 usages reserved for meaning review, both readers credited **0/64** complete definitions from either writer. The broad writer gained no meanings over repeated training or within-head input exchange, and lost seven to complete-gloss retrieval on the primary ballot. It failed the preregistered development criterion. [Assessment protocol](visual_dictionary_writer_assessment_protocol.md) · [Joined scores](evidence/visual_dictionary_assessment/result.json)

## What the readers credited

| Condition | Primary whole / 64 | Secondary whole / 64 | Both usages of a head, primary / 32 | Both usages, secondary / 32 |
|---|---:|---:|---:|---:|
| Broad dictionary | 0 | 0 | 0 | 0 |
| Repeated dictionary | 0 | 0 | 0 | 0 |
| Complete-gloss retrieval | 7 | 4 | 1 | 1 |
| Original neural writer | 0 | 0 | 0 | 0 |
| Broad writer on the other usage | 0 | 0 | 0 | 0 |

All credited answers ended and reproduced a complete TRAIN gloss. The primary reader found some relevant material in one broad answer, three repeated answers and 25 retrieved answers. Complete credit also required a specific, supported, grammatical standalone definition without an unsupported addition. Removing the stop requirement left all five arms’ whole-credit counts unchanged on both ballots. [Primary ballot](evidence/visual_dictionary_assessment/review/primary/ballot.json) · [Secondary ballot](evidence/visual_dictionary_assessment/review/secondary/ballot.json)

Against retrieval, the broad writer had **0 gains, 7 losses and 57 joint failures** on the primary ballot. The difference was −10.94 percentage points (95% paired headword bootstrap interval −20.31 to −3.13). At the stricter both-usages endpoint it lost one head, a difference of −3.13 points (−9.38 to 0). The secondary reader credited four of those seven retrieval answers and the same complete head. Broad minus retrieval was −6.25 points (−14.06 to 0) on individual usages for that reader. Comparisons with repeated training, the original writer and exchange were tied at zero at both endpoints for both readers. [Paired tables and intervals](evidence/visual_dictionary_assessment/result.json)

## First paired loss in release order

For **戀** in **留恋**, the broad writer produced “to state; to stake a state.” Retrieval returned “to be reluctant to part ways.” Both readers credited the latter for conveying the attachment expressed in 留恋. On the other usage, **戀愛**, they credited the retrieved “to love; to be in love; to date.” This was the only head on which both usages earned complete credit. The quoted English uses the Latin reading where printed Latin and Cyrillic letters share a tile. The archive contains both original Chinese usages and all ten answers. The first usage is `first_loss_vs_retrieval/usage_0.png`. No gain over retrieval or transition in either direction against repeated training occurred. [Original PNG specimens](evidence/visual_dictionary_assessment/specimens.zip)

## Wording and stopping across the full development population

| Condition | Stopped exact / 408 | EOS / cap | Distinct native strings | Outside own TRAIN wording / 408 | Outside broad TRAIN wording / 408 |
|---|---:|---:|---:|---:|---:|
| Broad dictionary | 0 | 368 / 40 | 127 | 367 | 367 |
| Repeated dictionary | 0 | 318 / 90 | 203 | 297 | 297 |
| Complete-gloss retrieval | 5 | 408 / 0 | 312 | 0 | 0 |
| Original neural writer | 0 | 309 / 99 | 142 | 408 | 399 |
| Broad writer on the other usage | 0 | 368 / 40 | 127 | 367 | 367 |

All 2,040 outputs contained at least one glyph. Every condition had zero both-exact heads out of 204. The broad training inventory comprised 158,173 dictionary pairs plus the common 36,808 usage–gloss links. Repeated training used 27,583 dictionary pairs plus the same usage cohort. The two archived controls retain their original usage-gloss membership flags. The last column applies one common inventory to all five arms. Counts outside training refer to entire pictured strings and include repeated emissions and capped prefixes. [Exact results](evidence/visual_dictionary_assessment/exact.json) · [Per-usage ledger](evidence/visual_dictionary_assessment/exact.jsonl.gz)

The 32 review heads were reserved before fitting from 124 eligible DEV heads after excluding the 80 in three earlier meaning panels. The review used 299 distinct source-and-answer cards, preserving all 320 arm instances. Each reviewer saw a separately shuffled set with the head, its individual usage and the English answer. They agreed on whole meaning for 296/299 distinct cards (κ = 0.723), including four joint credits and 292 joint rejections. The three disagreements were primary-only retrieval credits. Both readers were models with prior Kaikki review experience. These 32 heads were newly graded within a previously used development population. The evaluation covered DEV only. An independent calculation checked every exact comparison directly against the previously frozen definition PNG, recovered both ballots’ 640 arm judgments and reproduced the paired intervals and original specimen bytes. [Source reservation](evidence/visual_dictionary_assessment/reservation.json) · [Independent recount](evidence/visual_dictionary_assessment_recount.json)
