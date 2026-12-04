# Reading the subject of a Huayuanzhuang inscription from its image

Independent optical sign counts recovered the main subject of **42 of 76 hand-copied inscriptions**. A reader trained to use sign order recovered 30. Its closest-training-inscription control recovered 29 and its most frequent training answer recovered 27. On rubbings the corresponding counts were 25, 21, 13 and 27. Each account was read with the entire bone excluded from factual training. The original images, weights, code and held-piece predictions are available for both modalities. [Factual assessment](hyz_pictured_facts_assessment_result.md) · [Deployed reader](../models/hyz_factual_reader/) · [Order-free topic bank](../models/hyz_factual_reader/optical_topic.json)

## What the images support

The OBIMD source supplies a sign box and a reading order for each cell. From 95 accounted inscriptions on 52 bones, a reader of Adam C. Schwartz’s edition could assign 418 of 1,140 possible question–account answers. The only question with sufficient repeated values and within-bone contrasts for the registered comparison was “What is the main subject of this account?” Its eight answer categories included ritual, movement, weather and health. The 12 earlier matches and 83 additional alignments met the topic qualification only when pooled. The source images are modern digitizations of rubbings and hand copies. The question labels express one coding of a published scholarly interpretation. [Account addresses and image verification](hyz_account_alignment_result.md) · [Question definitions, coverage and uncertainty](schwartz_proposition_result.md)

On 26 same-bone pairs with different topics, the ordered system recovered both on one hand-copy pair and zero rubbing pairs. The sign-count reader recovered four hand-copy pairs and one rubbing pair. The sole ordered success was accounts 355.4 and 355.5, concerning prognosis and ritual. Selecting the nearest pictured sign sequence also recovered that pair. The criterion for an advantage from order failed. The 94 accounts with fully identified edition signs all had different sign inventories. One further account contained an unidentified sign. A natural test that holds the whole inventory constant while changing the proposition remains open. [Pair decisions](evidence/hyz_pictured_facts_assessment/pairs.jsonl.gz) · [Inventory audit](hyz_order_contrasts_result.md)

The distinction between the day of divination and the day of the proposed event mattered. The ordered hand-copy reader recovered 34 of 73 stated divination days, compared with 12 for sign counts, 22 for nearest retrieval and zero for the most frequent day. Only 42 of the 73 named days had appeared as answers in the corresponding training fold. On the 18 event-day questions the ordered reader recovered one on hand copies and zero on rubbings. These date results are exploratory. On rubbings the ordered reader recovered 61 of 78 polarity labels by always choosing the affirmative answer. It missed all 17 negatives. [Per-field results and original scores](evidence/hyz_pictured_facts_assessment/result.json)

## What the sign model learned

The 666,917-parameter image classifier learned 1,541 editorial sign identities from 70,785 Heji training positions. Each position was presented in one available optical view on each of twelve sweeps. A sparse first-order transition table and exact forward–backward inference used the remaining signs in the inscription to interpret each position. This raised sign recovery on held-out Heji hand copies from 6,441 to 6,834 of 8,195 and on rubbings from 5,274 to 6,067 of 8,215. Transferring those context statistics to Huadong reduced hand-copy recovery from 4,983 to 4,684 of 7,432 and rubbing recovery from 2,791 to 2,703 of 7,437. Hand copies and rubbings of a piece constitute repeated measurements. [Terminal training receipt](../models/oracle_account_reader/fit.json) · [Sign assessment with original gain and loss images](oracle_account_reading_assessment_result.md)

Lean proves the sparse inference rule yields the same site and neighbouring-sign probabilities as summing complete paths under the fitted transition model. On 64 training strips, sparse and dense routines made identical choices at all 322 positions. The sparse kernel took 0.032 seconds for the 64 strips against 1.398 seconds for the dense kernel. Their floating-point probability bytes sometimes differed. The measured factor of 43.8 applies to sequence inference after optical probabilities have been computed. [Proof, source cases and timing](heji_sequence_posterior_certificate.md)

## Comparison with a local vision–language model

On 45 rubbings, one reserved per bone, the ordered native reader gave 11 correct subjects and Qwen3-VL 8B gave eight. Three correct answers were shared, eight were native-only and five were Qwen-only. The paired difference was +6.7 percentage points with a 95% interval of −8.9 to +22.2. Both the unordered optical control and the training-majority control scored 14 on this panel. All 45 Qwen requests stopped naturally, including 12 explicit abstentions. The native reader had supervised examples from other pieces. Qwen received the same rubbing, one question and the common answer catalogue. Its pretraining exposure is unknown. [Paired case ledger](evidence/hyz_topic_comparison/cases.jsonl.gz) · [Original requests and responses](hyz_topic_qwen_release.md)

The restored native reader took 0.217 seconds in total for 45 topic decisions, including image decoding, optical classification, sequence inference and answer selection on one CPU core. The local Qwen HTTP requests took 33.484 seconds in total and the resident model occupied 10,210,393,456 GPU bytes. After dropping the first matched request the times were 0.210 and 29.807 seconds for 44 cases, a factor of 142 for these interfaces. The small panel leaves a wide accuracy interval. A general compute or matched-quality advantage across language tasks remains unmeasured. [Paired timing and accuracy](evidence/hyz_topic_comparison/result.json) · [Resource accounting](evidence/hyz_topic_qwen/cost.json)

## Reproduce an original held answer

Run from the repository root in the project Python environment. The first correct ordered rubbing in the comparator’s reserved order was 157.3, whose published interpretation the annotation classified as ritual. The first mistake was 264.4. The native answer was ritual, the Qwen answer was communication and the annotation was prognosis. Both held-reader replays below restore the question learner from eligible other pieces. [Original 157.3 rubbing](evidence/hyz_topic_comparison/examples/first_native_success/source.png) · [Original 264.4 rubbing](evidence/hyz_topic_comparison/examples/first_native_error/source.png)

```sh
python -m scripts.replay_hyz_topic --held-piece HD157 --view rubbing --source references/evidence/hyz_topic_comparison/examples/first_native_success/source.png
python -m scripts.replay_hyz_topic --held-piece HD264 --view rubbing --source references/evidence/hyz_topic_comparison/examples/first_native_error/source.png
```

For a new segmented strip, the full-data question bank uses the registered field names. The order-free topic command loads the optical sign-count bank. Exporting this bank reproduced all 190 archived topic predictions across the original folds and image types. The box layout is 64 pixels high with one 64-pixel cell per sign. [Full question interface](../scripts/read_hyz_fact.py) · [Optical topic interface](../scripts/read_hyz_topic.py) · [Independent fold verification](../models/hyz_factual_reader/optical_topic.json)

```sh
python -m scripts.read_hyz_topic --view facsimile --source inscription.png
python -m scripts.read_hyz_fact --view facsimile --question divination_day --source inscription.png
```

OBIMD images are credited to Bang Li and colleagues under CC BY 4.0. The published English translation is credited to Adam C. Schwartz. The release contains registered factual answer codes and source addresses. The original English book is held separately. [OBIMD](https://huggingface.co/datasets/KLOBIP/OBIMD) · [Schwartz edition](https://doi.org/10.1515/9781501505294)
