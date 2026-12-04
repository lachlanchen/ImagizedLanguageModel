# Factual reading of pictured Huayuanzhuang accounts

**The ordered sign reader missed the registered topic criterion on both image views.** On 76 accounts with a supported main subject, it recovered 21 topics from rubbings and 30 from hand copies. An unordered classifier using single-sign optical predictions recovered 25 and 42. The 26 pairs of accounts on the same piece with different topics offer a more direct test. The ordered reader identified both topics on zero rubbing pairs and one hand-copy pair. [Prospective decision rule](hyz_pictured_facts_protocol.md) · [Frozen predictions](evidence/hyz_pictured_facts/freeze.json) · [Independent scores](evidence/hyz_pictured_facts_assessment/result.json)

## Reading a new piece

Each of 52 folds withheld every annotated account on one piece. The remaining accounts supplied the answer vocabulary independently for each question. Authenticating all 190 canonical image strips found zero additional exclusions due to identical nonempty images across pieces in these folds. All eight topic codes occurred elsewhere in the training data whenever tested. The ordered arm used contextual sign predictions, first and last signs, and contiguous sign sequences of lengths one to three. The bag used single-sign optical predictions and unordered counts. The comparison measures those changes together. The nearest arm copied the answer on the closest training sign sequence for that question. [Source and annotation qualification](schwartz_proposition_result.md) · [All 95 account-level joins](evidence/hyz_pictured_facts_assessment/scores.jsonl.gz)

| View | Topic hits out of 76, ordered / bag / nearest / majority | Both topics right out of 26 pairs, same order | Pieces with a correct pair out of 9, same order |
|---|---:|---:|---:|
| Rubbing | 21 / 25 / 13 / 27 | 0 / 1 / 0 / 0 | 0 / 1 / 0 / 0 |
| Editorial hand copy | 30 / 42 / 29 / 27 | 1 / 4 / 4 / 0 | 1 / 2 / 2 / 0 |

The primary statistic gave equal weight to the 45 pieces with strict topic answers. The table reports percentage-point differences, percentile 95% intervals from 10,000 paired piece resamples, and individual-account transitions. Qualification required positive lower bounds against each control on each view and a correct contrast on each view. On hand copies, the unordered optical arm surpassed the ordered reader by 16.11 points, with an interval entirely above zero for that advantage. [Paired estimates](evidence/hyz_pictured_facts_assessment/result.json) · [Same-piece contrast decisions](evidence/hyz_pictured_facts_assessment/pairs.jsonl.gz)

| View | Ordered vs control | Equal-piece difference, pp [95% interval] | Ordered-only / control-only |
|---|---|---:|---:|
| Rubbing | Bag | −5.93 [−18.90, +7.78] | 7 / 11 |
| Rubbing | Nearest | +10.93 [−2.04, +24.44] | 13 / 5 |
| Rubbing | Majority | −5.56 [−15.93, +4.44] | 2 / 8 |
| Hand copy | Bag | −16.11 [−30.00, −2.22] | 6 / 18 |
| Hand copy | Nearest | +0.74 [−11.48, +12.96] | 7 / 6 |
| Hand copy | Majority | +7.41 [−4.44, +19.26] | 10 / 7 |

## What the individual questions measured

A strict answer was available in 418 of 1,140 account–question combinations. Of those 418 answers, 313 occurred in the corresponding training fold. The table includes every strict answer in the denominator, including the 105 unavailable in training. The native freeze also retains the predictions for all 722 unresolved instances. A single model reader coded these questions from the English edition. Each score concerns a categorical decision under that interpretation. The experiment elicited no full translations. [Codebook](evidence/schwartz_proposition/codebook.json) · [Feature ledger](evidence/schwartz_proposition/features.jsonl.gz)

| Question | Strict | Seen in training fold | Rubbing hits, ordered / bag / nearest / majority | Hand-copy hits, same order |
|---|---:|---:|---:|---:|
| Main subject | 76 | 76 | 21 / 25 / 13 / 27 | 30 / 42 / 29 / 27 |
| Narrow relation | 80 | 58 | 7 / 12 / 5 / 8 | 22 / 22 / 20 / 8 |
| Divination day | 73 | 42 | 8 / 0 / 9 / 0 | 34 / 12 / 22 / 0 |
| Event day | 18 | 2 | 0 / 0 / 0 / 0 | 1 / 2 / 0 / 0 |
| Divination time of day | 2 | 2 | 2 / 2 / 2 / 2 | 2 / 2 / 2 / 2 |
| Event time of day | 6 | 2 | 0 / 0 / 0 / 2 | 1 / 0 / 2 / 2 |
| Scoped polarity | 78 | 78 | 61 / 58 / 52 / 61 | 60 / 65 / 60 / 61 |
| Weather phenomenon | 4 | 4 | 4 / 4 / 4 / 4 | 4 / 4 / 4 / 4 |
| Actor | 20 | 19 | 13 / 11 / 12 / 13 | 15 / 15 / 15 / 13 |
| Patient or theme | 52 | 26 | 3 / 5 / 1 / 4 | 3 / 9 / 3 / 4 |
| Recipient | 3 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Place | 6 | 4 | 3 / 3 / 2 / 4 | 4 / 3 / 3 / 4 |
| **All supported questions** | **418** | **313** | **122 / 120 / 100 / 125** | **176 / 176 / 160 / 125** |

All four weather instances ask about rain. On rubbings, the ordered reader chose affirmative on every supported polarity instance, including all 17 negatives. On hand copies, it recovered one negative and missed two affirmatives. Neither view yielded a single ordered-reader pair with both polarities correct among five within-piece contrasts, including the HD139 rain pair. The nearest control recovered both sides of that pair on hand copies. A potentially useful exploratory result is divination day on hand copies, with 34/73 for the ordered reader, 12/73 for the bag and 22/73 for nearest. Only two pieces had an internal divination-day contrast under the same narrow relation, below the registered qualification threshold. [All fields and contrast denominators](evidence/hyz_pictured_facts_assessment/result.json)

On the twelve earlier literal transcription matches, the ordered reader gave 1/12 rubbing and 3/12 hand-copy topics, with 12/58 and 22/58 strict question instances correct. On the 83 extended alignments, it gave 20/64 and 27/64 supported topics, with 110/360 and 154/360 supported question instances correct. The earlier and extended sources share six pieces. Each such piece was withheld intact. [Tier-specific counts for every arm](evidence/hyz_pictured_facts_assessment/result.json)

## Original pictured cases

Selection followed the numeric piece and original group order of the freeze. For each view, the first gain and loss compare the ordered reader with the nearest source. On rubbings, 34.1 gained ritual over hunting/warfare and 103.1 lost weather to ritual. On hand copies, 237.14 gained communication over prognosis and 139.1 lost prognosis to communication. The sole ordered-reader contrast success on a hand copy was 355.4 (prognosis) together with 355.5 (ritual). Nearest also recovered both. The index gives the original image member, every sign box, page and bounding box for the private edition reading, all four predictions and the unmodified source PNG address. [Native PNGs](evidence/hyz_pictured_facts_assessment/specimens.zip) · [Specimen coordinates and answers](evidence/hyz_pictured_facts_assessment/specimens.json) · [Nearest training accounts and ties](evidence/hyz_pictured_facts_assessment/nearest_witnesses.json)

The scorer authenticated the frozen bindings and reconstructed every training roster. It independently recomputed both direct controls from the source-ordered training labels and frozen sign predictions. A second pass rejoined all 9,120 emitted categorical predictions to the two initial annotation passes and their corrections, rechecked the six bootstrap intervals, reconstructed all 26 topic pairs and verified the six archived source strips byte for byte. The book’s renderings remain private. OBIMD supplies the original rubbing and hand-copy images under CC BY 4.0. [Scorer](../scripts/assess_hyz_pictured_facts.py) · [Recount receipt](evidence/hyz_pictured_facts_assessment/recount.json) · [OBIMD deposit](https://huggingface.co/datasets/KLOBIP/OBIMD/tree/4820d2f11a8f45f3347591fdcd5f6466706b0dce) · [Schwartz edition](https://doi.org/10.1515/9781501505294)
