# E21: the order of the scripts in time, from their shapes (result)

**Partly recoverable, by the registered rule. The six historical stages sort into exactly their historical order from pairwise shape similarity, the one order of 360 with fewest violations. With modern print added as a seventh stage, print falls between seal and clerical, and the historical order ranks 8 of 2,520.**

[Protocol, registered before any code](chronology_from_shape_protocol.md) · evidence: [`result.json`](evidence/e21_chronology/result.json) · code: [`scripts/e21_chronology.py`](../scripts/e21_chronology.py) · theorem: `ends_least_similar`, `order_recovered` in `Chronology.lean`

## Data

516 characters attested in all six historical stages and available in modern print; 93,664 images. Similarity between two stages is the mean, over characters, of the best-match cosine similarity of blurred 32×32 cells.

## Similarity matrix

| | oracle | bronze | Spr. & Aut. | Warring St. | seal | clerical | print |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle bone | | 0.749 | 0.731 | 0.739 | 0.724 | 0.595 | 0.622 |
| bronze | | | 0.757 | 0.754 | 0.733 | 0.615 | 0.644 |
| Spring and Autumn | | | | 0.763 | 0.742 | 0.625 | 0.650 |
| Warring States | | | | | 0.757 | 0.689 | 0.699 |
| seal | | | | | | 0.617 | 0.658 |
| clerical | | | | | | | 0.630 |

## Seriation

| Stages | Orders | Violations, historical order | Fewest | Rank of the historical order | Bootstrap: historical order is the unique best |
|---|---:|---:|---:|---:|---:|
| Six historical | 360 | 3 | 3 | 1 | 92 % |
| Seven, with print | 2,520 | 9 | 5 | 8 | 0 % |

* **Registered decision: partly recoverable** (rank within the best 1 % of 2,520, not first).
* The best seven-stage order is the historical one with the last two exchanged: …, seal, print, clerical.
* In resamples of the characters, every adjacent pair of the historical order stays adjacent in at least 99.9 % of cases, except seal–clerical, which never does.

## Reading

* The first five stages form a chain in these images: similarity falls with distance in time, as copying predicts.
* Clerical is the exception. It is closest to Warring States writing (0.689) and less like seal (0.617). That is the break the protocol named in advance, and it agrees with palaeography: clerical script grew out of everyday Qin brush writing, alongside the formal seal script.
* Print is closest to Warring States (0.699) and seal (0.658), and no closer to clerical (0.630) than to oracle bone (0.622). The clerical images are few (one or two per character) and come from stone rubbings, so medium is confounded with stage, as the protocol also noted.
* The second measure, from the cross-era encoder's embeddings, does worse (rank 14; it moves Spring and Autumn to the front). The encoder was trained to pull every stage towards print, which removes some of what separates the stages.
