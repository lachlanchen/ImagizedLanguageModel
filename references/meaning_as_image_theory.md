# Meaning as image: store by superposition, read by resonance

**Status, 30 November 2026.** The mathematics below is machine-checked (`formal/ilm_theory/IlmTheory/Associative.lean`, `Counts.lean`, `Efficiency.lean`). The first tests are in: meaning fields built by counting put related characters together, and classes drawn from them help a count learner a little. No test yet shows the exponent of the learning curve rising, which is what a lasting advantage needs.

## The claim

Language is image at every level. A glyph is an image of ink. A meaning can be an image too: a field over a fixed grid, in which each cell records how strongly the unit keeps company with one thing. Learning is then adding fields together, and understanding a context is finding the stored fields that resonate with it. Neither step needs a gradient.

## Objects

* **A field** is a vector in a real inner-product space, shown as a 32×32 picture.
* **A key** is the fixed field of a context unit.
* **Storing** an item with key *k* and value *v* adds *v·k* to the memory: `superpose`.
* **Reading** with a key takes the inner product of the key with the memory.
* **Resonance** over many stored items weights each by exp(β · similarity) and normalizes, which is the softmax of attention with sharpness β.

## What is proved

| Statement | Lean name | What it gives the design |
|---|---|---|
| The memory of two texts is the sum of their memories. | `superpose_merge` | Shards, eras and scripts are learned apart and added. |
| The memory does not depend on the order of the text. | `superpose_order_free` | No curriculum, no forgetting, one pass. |
| Reading with a unit key returns the stored value to within ε times the total size of the other values, when the other keys are within ε of orthogonal. | `readout_crosstalk` | The price of holding many things in one field is bounded by how distinct their keys are. |
| With orthogonal keys reading is exact. | `readout_exact` | The count memory of E14 is this memory with one key per context. |
| If the best match beats every other stored item by a margin Δ, softmax retrieval gives it weight at least 1/(1 + (N−1)e^(−βΔ)). | `softmax_margin`, `softmax_weight_lower` | Attention is exact lookup in the limit of sharp resonance, and how sharp it must be is a formula. |
| Counts are a sufficient statistic with a closed-form optimum. | `counts_sufficient`, `count_mle` | Nothing is lost by storing counts instead of the text. |
| Two learners on power-law curves with equal exponents differ by a constant factor of data at every quality; with unequal exponents the factor grows as a power of the data. | `constant_multiplier`, `multiplier_grows` | A thousandfold and lasting advantage has to come from the exponent. |

## What other fields already know (not our results)

* **Physics.** A memory that stores patterns by adding outer products and recalls by relaxing to the nearest one is a Hopfield network; with an exponential interaction its capacity grows exponentially in the dimension, and its update rule is the attention softmax (Hopfield 1982; Krotov and Hopfield 2016; Ramsauer et al. 2020). Holography stores by interference and recalls by illumination with a reference beam, the same algebra of superposition and correlation.
* **Neuroscience.** The hippocampus stores an episode at once and the neocortex learns slowly from replay (McClelland, McNaughton and O'Reilly 1995). The count memory and page cache are the fast system; a gradient learner is the slow one. Cortex is laid out as maps, so that neighbouring cells respond to related things; a meaning field with its anchors ordered is such a map.
* **Computing.** Sparse distributed memory (Kanerva 1988), holographic reduced representations (Plate 1995) and random indexing (Kanerva, Kristoferson and Holst 2000) build meaning by adding random patterns of neighbours, in one pass.

## What has been measured

| Test | Result |
|---|---|
| E14, E22 | The count memory, which is the orthogonal-key case, reaches 5.27 bits per Chinese character from 67 million characters in two CPU-minutes, and follows a power law with exponent 0.25. |
| E25 | Meaning fields from 8.4 million characters: the nearest fields to 河 (river) are 江 湖 海 淮 溪 岸; to 病 (illness), 毒 疾 染 菌 症 疫. Their agreement with the meaning part of the character's shape is three times chance but fails the registered measure. |
| E26 | Classes of similar field, used to predict the next character's class, lower the count system's loss by 0.01 to 0.03 bits, more at small data; shuffled classes give nothing. |

## What would make it a thousand times cheaper

* **Compute.** Already past a thousand at low quality: the count memory matches a small transformer's two-pass loss with about 3,000 times less computation. The ratio falls as quality rises.
* **Data.** Needs a larger exponent. An exact-match memory cannot have one: a context it has not seen tells it nothing. A memory that reads by resonance can use contexts that are merely alike. The next test, E28, keeps the target exact and lets the context match by meaning class.
* **What would falsify the idea.** If matching contexts by meaning lowers the loss by a constant that shrinks with data, as E26's classes do, the exponent is unchanged and the advantage is a constant factor.
