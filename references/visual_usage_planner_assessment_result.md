# Can a word planner write a complete English gloss for a pictured Chinese usage?

The planner and complete-gloss retrieval each produced **7 complete, supported definitions for 48 usages**. Five successes were shared. The planner gained two and lost two against retrieval, giving a paired difference of zero percentage points (95% headword-bootstrap interval −8.33 to +8.33). Both systems explained both usages on the same two of 24 headwords. The planner gained three usages over source exchange and seven over the old free writer. The registered requirement to improve over every control failed on retrieval. [Signed ballot and counts](evidence/visual_usage_planner_assessment/result.json) · [Decision rule](visual_usage_planner_assessment_protocol.md)

## Meanings on the newly reserved 24 heads

| Answer | Whole, stopped / 48 | Both usages whole / 24 | Grammatical / 48 | Some fitting cue / 48 | Planner gains / losses by usage |
|---|---:|---:|---:|---:|---:|
| Planned word in a learned frame | 7 | 2 | 47 | 15 | — |
| Complete-gloss retrieval | 7 | 2 | 48 | 16 | 2 / 2 |
| Other usage's planned answer | 4 | 1 | 47 | 13 | 3 / 0 |
| Prior neural writer | 0 | 0 | 3 | 0 | 7 / 0 |

Of the 48 planned answers the reviewer considered seven supported, four possible and 37 incompatible. Fifteen had some word that fit the intended meaning, including the seven whole successes. Whole credit also required sufficient specificity, grammaticality, completeness and no unsupported addition. The visible-prefix and stopped whole counts coincided. Compared with exchanged replies the per-usage whole-credit difference was +6.25 percentage points (95% interval 0 to +16.67). Compared with the old writer it was +14.58 points (+4.17 to +27.08). Both-usage head gains/losses were 0/0 against retrieval, 1/0 against exchange and 2/0 against the old writer. [Joined votes](evidence/visual_usage_planner_assessment/review/joined.json)

The planner and retriever emitted identical pixels on 35 of the 48 usages. After collapsing repeated answers within a source, one masked reviewer judged 126 distinct cards. Each displayed one original headword, one usage and one English answer. The reviewer had previously assessed another Kaikki panel and worked on earlier English and Chinese reviews. They received the same source context for every arm, without the associated candidate definitions, answer origins, other usage or scores. An independent join by the three visible PNG hashes reproduced all 192 arm assignments and all paired comparisons. These judgments give a single model reader's interpretation of the Chinese usages. Human agreement is unmeasured. [Original ballot](evidence/visual_usage_planner_assessment/review/ballot.json) · [Masked packet](evidence/visual_usage_planner_assessment/review/packet.json)

All seven credited planned replies reproduced complete training glosses. None equalled its attached development gloss exactly. The panel contained one planned answer with wording absent from complete training glosses; it received no whole credit. The retrieval control's seven supported answers included one exact match. The distinction matters here because several English definitions can express the same Chinese sense.

## First outcomes in source order

The four specimen directories retain both usages of the selected head, every original answer and a source sidecar. All 44 named PNGs matched the emission archive byte for byte. [Original specimens](evidence/visual_usage_planner_assessment/specimens.zip)

- **First gain over retrieval, 球 in 球迷.** The planner gave “ball games (as a whole); ball sports,” which identifies what the fan follows. Retrieval gave the globe or world sense. On the other usage, 氣球, the planner gave “to blow; to puff.” The first gain did not complete the pair.
- **First loss to retrieval, 遞 in 请把盐递给我。** The speaker asks someone to pass the salt. The planner wrote “to return an object; to give back,” adding prior possession that the request does not imply. Retrieval included “to pass on” and earned credit.
- **First fully credited pair, 仲.** Both systems gave a continuing “still; yet” sense for 仲未得住。 and the middle of summer for 仲夏. They emitted identical answers on both usages.
- **First failed pair, 咪咪.** Both systems gave “duck” twice. The reviewer found no support for that animal in either the colloquial first usage or the second usage calling to a pet.

## All development usages

The planner reproduced four of 408 complete editor-attached definitions. A trained retriever that returned an entire training gloss reproduced five. Three exact answers were shared, one occurred only for the planner, and two occurred only for retrieval. Each of the planner's four exact answers already existed as a complete training gloss. No arm exactly reproduced both senses of any headword. [Full case ledger](evidence/visual_usage_planner_assessment/exact.jsonl.gz) · [Exact and stopping counts](evidence/visual_usage_planner_assessment/exact.json)

| Answer | Exact / 408 | EOS / 408 | Single word | Complete training gloss | Distinct output images |
|---|---:|---:|---:|---:|---:|
| Planned word in a learned frame | 4 | 408 | 55 | 398 | 309 |
| Complete-gloss retrieval | 5 | 408 | 37 | 408 | 312 |
| Other usage's planned answer | 0 | 408 | 55 | 398 | 309 |
| Prior neural writer | 0 | 309 | 0 | 0 | 142 |

The planner returned the same pixels as retrieval on 284/408 usages. Its outputs ranged from three to 130 cells, with a median of 25. Ten replies assembled a full sequence absent from the 13,324 distinct training glosses. None exactly reproduced an attached definition. The prior writer reached its cap on 99 usages. There were no blank replies. Recounting directly from the original target cells and answer PNGs reproduced all four exact totals. An independent checkpoint replay reproduced 408 planned outputs and traces, 408 retrieved outputs, every exchange and every archived prior output and stop. Four standalone CLI calls also reproduced the original pixels and traces. [Frozen inputs and answers](evidence/visual_usage_planner/) · [Independent replay](evidence/visual_usage_planner_replay/replay.json)

## Population and exposure

The comparison used all 204 Kaikki development headwords and both usages at each head. The producer received the Chinese headword and a single Chinese usage, without the offered English definitions. The requested answer is an English definition of the Chinese headword in that usage. The target is one attested dictionary gloss; a different complete definition can also be valid. [Training and inference protocol](visual_usage_planner_protocol.md) · [Corpus and licensing](kaikki_chinese_senses_result.md)

The panel of 24 headwords was fixed before this fit, by hashing the 180 outside the preceding 24-head meaning panel. The 204-head development set had already undergone full exact scoring and source analyses. None of the new 24 appeared as training headwords or repeated a complete training usage. Twenty-one of the 24 headword strings appeared within other training usages. All cells making up these 24 headwords occurred in training inputs, and six of their 48 attached complete definition images had occurred as training glosses. Across the 204 heads the corresponding headword-substring count was 160. The reserved test split remained closed. [Pre-fit registration](visual_usage_planner_assessment_protocol.md) · [Reserved heads and input hashes](evidence/visual_usage_planner_assessment/reservation.json) · [Earlier exposure counts](kaikki_example_sense_assessment_result.md)
