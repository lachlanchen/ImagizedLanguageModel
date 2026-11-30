# E20: how much sound a shape carries (result)

**The phonetic part of a Chinese character gives 4.87 bits of its Mandarin syllable, 60 % of the syllable's uncertainty. The hint is not sharper for older stages of the language: it gives more bits about them, because they distinguish more rimes, but removes a smaller share of what there is to know.**

[Protocol, registered before any analysis](sound_in_shape_protocol.md) · evidence: [`result.json`](evidence/e20_sound_in_shape/result.json) · code: [`scripts/e20_sound_in_shape.py`](../scripts/e20_sound_in_shape.py) · data: [`datasets/ilm_etym/zh`](../datasets/ilm_etym/README.md)

## Endpoint 1: each stage on its own characters

Leave-one-out: each character's reading is predicted from the other characters that share its phonetic part.

| Stage | Characters | Classes | Bits given by the phonetic part | Share of uncertainty removed |
|---|---:|---:|---|---:|
| Mandarin, syllable | 13,407 | 405 | 4.87 [4.76, 4.98] | 60 % |
| Cantonese, syllable | 12,230 | 601 | 5.21 [5.10, 5.32] | 60 % |
| Middle Chinese, syllable | 8,833 | 1,730 | 5.17 [5.01, 5.32] | 49 % |
| Old Chinese, rime | 8,433 | 292 | 4.05 [3.94, 4.17] | 54 % |

**Registered decision: the shape carries sound.** The Mandarin lower bound (4.76) is above 0 and above the shuffled control.

## Endpoint 2: the rime, on the 8,173 characters recorded at all four stages

| Stage | Rime classes | Bits | Share removed |
|---|---:|---:|---:|
| Old Chinese | 290 | 4.03 | 53 % |
| Middle Chinese | 159 | 3.99 | 60 % |
| Cantonese | 53 | 3.37 | 63 % |
| Mandarin | 35 | 2.89 | 64 % |

**Registered decision: the hint is not sharper for older stages.** The share removed is 10 points lower for Old Chinese than for Mandarin (−0.103 [−0.120, −0.087]) and 3 points lower for Middle Chinese (−0.035 [−0.047, −0.022]). The registered prediction was the opposite order.

## Reading

* In bits, the phonetic part says more about older stages (4.0 against 2.9 bits of rime). Those stages have more rimes to tell apart, and mergers since have left Mandarin with 35.
* As a share, it says less. Two things can produce that: mergers make the modern classes coarser and so easier to hit, and each character is given its first listed reading, which for a character with several readings may not be the one its phonetic part records.
* The Old Chinese figures are not independent evidence. Reconstructions of Old Chinese were built partly from phonetic series, as the protocol noted in advance.

## Controls

* **Shuffled series:** −3.03 bits for the Mandarin syllable. The protocol expected 0. The estimator gives the series a fixed weight against the background, so a series that says nothing costs about log₂ of its size; a negative control value is what an uninformative series produces.
* **Semantic part in place of the phonetic part:** −2.58 bits. The part that records meaning says nothing about sound.

## Clarification made before any number was seen

The reference distribution is smoothed by 0.5 per class, so that a reading found on no other character has a finite cost. The protocol's formula was undefined in that case.
