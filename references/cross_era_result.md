# E17: one sign across eras (result)

**A small encoder trained on half of the characters recognises the other half across script stages far better than raw pixels do, so the way forms change is learnable and transfers. It is not yet good enough to let the modern-language memory read a seal-script page: that reading costs 3.5 bits per character more than the modern page.**

[Protocol, registered before any training](cross_era_protocol.md) · evidence: [`result.json`](evidence/e17_cross_era/result.json), [data receipt](evidence/e17_cross_era/data.json) · code: [`scripts/train_cross_era.py`](../scripts/train_cross_era.py) · weights: `models/e17_cross_era/`

## Setup

* **Data:** EVOBC, 229,170 images of 13,714 characters in six stages (oracle bone, bronze, Spring and Autumn, Warring States, seal, clerical), each reduced to a 32×32 cell.
* **Split:** by character. Two encoders are trained, each on one half of the characters, and each is tested only on the other half.
* **Training:** 3,000 updates of 256 images, pulling every historical image towards the modern printed cell of its character. About 30 minutes per encoder on two CPU threads.
* **Controls:** raw pixels, and the same encoder untrained.

## Endpoint 1: held-out characters, top-1 match to the modern form

The gallery holds about 5,400 modern characters the encoder never saw in any form. Chance is 0.02 %.

| Stage | Images | Raw pixels | Untrained | **Learned** | Learned − raw | Ratio | Learned top-10 |
|---|---:|---:|---:|---:|---|---:|---:|
| Oracle bone | 73,609 | 0.34 % | 0.09 % | **2.42 %** | +2.08 [+1.62, +2.57] | 7.2 | 10.0 % |
| Bronze | 43,774 | 0.76 % | 0.21 % | **4.07 %** | +3.31 [+2.60, +4.09] | 5.3 | 15.5 % |
| Spring and Autumn | 8,254 | 0.33 % | 0.07 % | **2.28 %** | +1.95 [+1.43, +2.55] | 7.0 | 8.8 % |
| Warring States | 74,588 | 0.80 % | 0.34 % | **5.13 %** | +4.33 [+3.44, +5.39] | 6.4 | 18.8 % |
| Seal | 13,383 | 0.45 % | 0.11 % | **11.49 %** | +11.04 [+10.42, +11.65] | 25.6 | 35.5 % |
| Clerical | 3,568 | 1.82 % | 0.53 % | **10.20 %** | +8.38 [+7.33, +9.52] | 5.6 | 30.7 % |

**Registered decision: the way forms change is learnable and transfers** (the ratio is at least 2 for seal and for clerical). Intervals are from the character bootstrap.

Against the whole modern inventory of 22,298 glyphs, learned top-1 is 5.0 % for seal and 4.5 % for clerical, with top-10 of 19.7 % and 17.1 %.

## Endpoints 3 and 4: reading a page in an old script with the modern memory

The Chinese test text was re-rendered with one historical image per character, where one exists. Each image was recognised by the encoder that had not trained on that character, and the recognised characters were fed to the frozen count system of [E14](counts_cache_induction_result.md).

| Page | Characters re-rendered | Share of test tokens | Recogniser | Tokens recognised | Bits per character | Above the modern page (5.860) |
|---|---:|---:|---|---:|---:|---|
| Seal | 9,091 | 72.2 % | raw pixels | 0.3 % | 9.578 | +3.72 [+3.29, +4.09] |
| Seal | | | **learned** | 3.2 % | 9.313 | +3.45 [+3.03, +3.81] |
| Clerical | 2,890 | 67.3 % | raw pixels | 0.5 % | 9.359 | +3.50 [+3.05, +3.88] |
| Clerical | | | **learned** | 4.4 % | 9.048 | +3.19 [+2.78, +3.53] |

**Registered decision: the modern memory does not read the seal page** (the bar was 1 bit; the result is 3.45).

## Reading

* The encoder never saw the tested characters, so what transferred is the regularity of the change itself: how a seal or clerical shape relates to its printed descendant.
* Recognition in isolation is the limit. A wrong character is fed to the memory at 96 of 100 covered positions, and the memory then predicts from a corrupted history.
* The recogniser decided each character without context. A reader of an old script uses the surrounding text: the memory's own prediction narrows the candidates to a few dozen. The next registered test, [E19](contextual_reading_protocol.md), combines the two by Bayes' rule.

## Run record

The first run trained both encoders and was then killed by the kernel for memory (exit 137) during evaluation, which ranked 110,000 queries against the gallery in one matrix. The ranking is now done in chunks of 4,096 queries. The encoders were reloaded from the weights saved before the kill; nothing was retrained and no criterion changed. The killed run's log is kept at [`train_killed_exit137.log`](evidence/e17_cross_era/train_killed_exit137.log); its CPU-second count was lost with the process, so training cost is reported in wall-clock seconds only (2,082 s and 1,699 s on two threads).
