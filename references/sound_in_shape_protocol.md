# E20: how much sound a shape carries, across stages of the language (registered protocol)

Registered 30 November 2026, before any analysis code was written. Only coverage counts had been looked at.

## Question

Most Chinese characters contain a component that hints at their sound. How many bits of a character's reading does that component give, and does the hint get sharper for older stages of the language, as it should if sound change has eroded it?

## Data

The character tables of the ILM-Etym dataset (`datasets/ilm_etym/zh`):
* **Phonetic component:** the consensus component of 13,820 characters in 2,490 series, from Wiktionary, Make Me a Hanzi and Xu Shen's own analysis in the Shuowen Jiezi.
* **Readings**, each as one class label per character (the first listed reading):

| Stage of the language | Source | Characters covered | Class |
|---|---|---:|---|
| Old Chinese (before 200 BCE) | Zhengzhang reconstruction, Wiktionary | 8,433 | rime: the reconstruction with its initial consonants removed |
| Middle Chinese (about 600 CE) | Baxter transcription, Wiktionary | 8,833 | syllable without tone letter |
| Cantonese (modern) | Unihan | 12,230 | syllable without tone |
| Mandarin (modern) | Unihan | 13,407 | syllable without tone |

A second class per stage, the **rime** alone (the syllable without its initial), is reported for all four so that they can be compared on equal terms.

## Estimator

Plug-in mutual information is biased upwards when classes are small, so the measure is predictive and leave-one-out:

* For character *c* with phonetic component *p*, the reading is predicted from the other members of *p*'s series (and the component's own reading when it has one): *q(s) = (n_s + λ u(s)) / (N + λ)*, where *u* is the distribution of the reading over all other characters and λ = 1.
* **Information** = the mean of log₂ *q(s_c)/u(s_c)* over characters, in bits per character. The **share of sound entropy removed** is that divided by the leave-one-out cross-entropy under *u*.
* Characters whose series has no other member with a reading are scored with *q = u* (zero information) and counted.
* Intervals: bootstrap over series, 2,000 resamples.

## Endpoints

1. Information and share removed for each of the four stages, on each stage's own covered characters.
2. The same on the **common set**: characters covered by all four.
3. A control: the same estimator with the series shuffled among characters (information should be 0).
4. For comparison, the same estimator with the **semantic** component in place of the phonetic one (it should say little about sound).

## Decision

* **The shape carries sound** if the Mandarin information on endpoint 1 has a lower bound above 0 and above the shuffled control's upper bound.
* **The hint is sharper for older stages** if, on the common set and for the rime class, the share removed is ordered Old Chinese ≥ Middle Chinese ≥ Mandarin, with the Old Chinese − Mandarin difference having a lower bound above 0.
* Otherwise report the order found. There is no other class definition and no rerun.

## Caveat registered in advance

Reconstructions of Old Chinese were themselves built partly from phonetic series, so a high Old Chinese figure is not independent evidence. Middle Chinese rests on rhyme dictionaries and is the cleaner historical comparison; the report must say so.
