# E34: the page as one image (result)

**It pays, it is worth having, it grows with text, and it is owed to the images. Tilting the count memory by how well each candidate fits a 64×64 image of the page lowers the loss from 5.860 to 5.743 bits per character at 2²³ training characters: a gain of 0.117 bits [0.076, 0.147]. The gain was 0.015 bits at 2¹⁹ characters and 0.072 at 2²¹. With the topic images shuffled among characters the same pipeline loses 0.116 bits. Every registered decision holds, and the prediction that most of the gain falls on characters not yet on the page holds too. No gradient step is taken.**

[Protocol](page_image_protocol.md) · [frozen result](evidence/e34_page_image/result.json) · code `scripts/e34_page_image.py` · theory `formal/ilm_theory/IlmTheory/PageImage.lean` · figure `publication/ilm-theory/nature/figures/page_images.png`

## What is computed

For each of the 4,096 most frequent characters *h* and each candidate *c*, the training text is counted for how often *c* was a target with *h* standing 4 to 64 positions before it. That gives each character a **topic image** *T_c*, a 64×64 field of log-ratios. A page's image is the histogram of its characters beyond the nearest three. The fit of a candidate is one inner product, and the count memory's prediction is multiplied by exp(λ · fit) and renormalised. By `log_pool_optimal`, the base rate tilted by this fit is the distribution closest on average to what each character of the page predicts by itself.

## Registered endpoints

| Training characters | E14 count system | with the page-image tilt | gain (bits) | chosen on development text |
|---|---|---|---|---|
| 2¹⁹ | 7.305 | 7.290 | 0.015 [−0.002, 0.027] | κ = 300, λ = 0.5 |
| 2²¹ | 6.498 | 6.426 | 0.072 [0.047, 0.087] | κ = 300, λ = 1 |
| 2²³ | 5.860 | **5.743** | **0.117 [0.076, 0.147]** | κ = 300, λ = 2 |

Intervals are 95% article-bootstrap intervals of the paired difference on the 262,144 test targets.

At 2²³ characters:

| | bits | gain |
|---|---|---|
| Tilt by the page image | 5.743 | 0.117 |
| Control: topic images shuffled among characters (its own best setting, λ = 0.5) | 5.976 | −0.116 [−0.126, −0.107] |
| Secondary: the page-image distribution as one more expert in the mixture, no tilt | 5.844 | 0.016 [0.009, 0.025] |

By whether the target had already appeared in its window:

| Target | share of targets | gain at 2¹⁹ | 2²¹ | 2²³ |
|---|---|---|---|---|
| not yet on the page | 73% | −0.005 | 0.052 | 0.090 |
| already on the page | 27% | 0.070 | 0.126 | 0.191 |

Cost at 2²³: 10 CPU-seconds to count the topic table (64 MB as 32-bit floats). Scoring took 1,094 CPU-seconds here because every one of 16 settings was evaluated over all 22,298 characters at every position; one setting is a small fraction of that.

## Decisions, as registered

* **It pays** (interval of the paired difference at 2²³ below zero): **yes**.
* **It is worth having** (at least 0.02 bits): **yes**, 0.117.
* **It grows with text** (2²³ > 2²¹ > 2¹⁹): **yes**, 0.015 → 0.072 → 0.117.
* **Attributable to the images** (shuffled control gains no more than a quarter of it): **yes**; the control loses as much as the images gain.
* **Predicted, most of the gain on targets not yet on the page:** **yes**. They are 73% of targets and gain 0.090 bits each, 56% of the total.

## Reading

* This is the first use of a meaning image that moves prediction by more than a hundredth of a bit. Classes of near-neighbour images gave 0.006 bits ([E26](meaning_classes_result.md), E28). The difference is what the image is of: near neighbours repeat the four-character memory, and the page's subject is something that memory does not have.
* **The form of the combination matters more than the evidence.** The same page-image distribution added as an expert gives 0.016 bits; used as a tilt it gives 0.117. An added expert can only spread probability; a tilt moves it among the count memory's own candidates (`mixture_le_max`, `tilt_can_sharpen`).
* The gain is larger at 2²³ than the copy memory's at the same size (0.099 bits, [E29](corpus_induction_result.md)), and the two use different evidence: one what the page is about, the other where the recent words were seen before. Whether they add is the next test.
* The page calls for the right things. After 64 characters about the sage kings Yao and Shun the image calls first for 禹, their successor Yu, then 讓 (yield) and 繼 (succeed); after a passage on forest it calls for 灌 (shrub), 湿 (wet), 暖 (warm), 盆 (basin); after a list of actors born in 1986, for 男, 優, 偶, 俊 and the sports 棒 and 籃. None of these characters is on the page (figure; development text, descriptive).

## Limits

* One language and one test set; an encyclopaedia has pages with strong subjects.
* The page is 64 characters. A longer history should sharpen the image; it is not measured here.
* Part of the gain on characters already on the page overlaps the page cache: a character's topic image is strong for the character itself. The diagonal was not removed, as registered.
* λ grew with the amount of text (0.5, 1, 2). The grid's largest value was 4, so the choice was not at the edge.
