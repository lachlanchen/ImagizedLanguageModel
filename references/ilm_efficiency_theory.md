# Where a thousandfold could come from, and where it cannot

**Status.** Theory written on 29 November 2026 alongside the registered comparisons in [ptlm_v3_efficiency_protocol.md](ptlm_v3_efficiency_protocol.md). Proved statements cite their Lean names in [`formal/ilm_theory`](../formal/ilm_theory/) (52 audited results, no `sorry`). Measured statements cite [the result](ptlm_v3_efficiency_result.md). Everything else is labelled as hypothesis.

## The question made precise

A multiplier is a ratio of costs at **matched quality** Q:

$$M_{\text{cost}}(Q)=\frac{\text{cost of the baseline to reach }Q}{\text{cost of the visual system to reach }Q}.$$

Here cost means one of parameters, training compute, inference compute or stored bytes. These are never summed into one number. Q is a stated endpoint, such as held-book next-run log-loss. **A multiplier without its Q and its cost type is not a claim.** Three structural sources can produce large ratios, and one source cannot.

## What cannot give a multiplier: information

Clean print is an injective rendering of its text. So a page image tells a Bayes-optimal predictor exactly what its transcription tells it (`injective_no_excess`), and no visual system can learn more from clean print than from the same text. Any advantage is an advantage of **inductive bias, parameterisation or computation**. An information advantage exists only where text is lossy: specimen identity, unseen glyph shapes, handwriting and layout.

This agrees with the 2025–26 literature on optical context compression. [DeepSeek-OCR](https://arxiv.org/abs/2510.18234) and [Glyph](https://arxiv.org/abs/2510.17800) report 3–10× visual-text compression, but independent tests find it no better than truncation for language modelling ([Lee et al.](https://arxiv.org/abs/2512.03643); [Visual Merit or Linguistic Crutch?](https://arxiv.org/abs/2601.03714)).

## Source 1: the lexicon is a function, not a table (parameters)

A token model stores one learned row per word type, V·d input parameters, plus another V·d if the output is untied. A glyph reader computes a word's code from its letter cells with an encoder whose size does not depend on V:

$$\frac{\text{lexical parameters (token)}}{\text{lexical parameters (glyph)}}=\frac{V\,d}{c_{\text{glyph}}(d)}.$$

The ratio grows linearly with the vocabulary. Heaps' law, V(N) ≈ K N^β with β ≈ 0.5–0.7, makes V grow without bound with the corpus. Multilingual, historical and logographic lexicons are much larger again.

**Measured (E2):**
* The glyph lexicon has 66,208 parameters; the token table for V = 119,507 runs has 11,472,672, a **173× ratio**.
* The whole model is 31.9× smaller.
* At the **same** training, the glyph model is *better*: 4.870 vs 4.903 nats, and 70 vs 47 LAMBADA final words.

So this is a parameter advantage at matched quality, measured. With these constants the lexical ratio reaches 1,000× at V ≈ 690,000 types. That is a formula, not a measured quality claim at that V.

A second effect has no finite ratio: a token model has no learned representation for an unseen type. The glyph encoder scores any spelling from its pixels.

## Source 2: storage versus computation (training compute)

The count memory stores each observed collocation at a few integer operations per occurrence. Gradient descent spends 6·P FLOPs per token on every parameter whether or not the token carries anything new.

*Hypothesis H1′*, from the empirical capacity of about 2 bits per parameter after roughly 10²–10³ exposures (Allen-Zhu & Li 2024): memorising F independent facts by SGD needs P ∝ F parameters and T ∝ eF tokens, so its compute grows like **F²**. Counting grows like **F**. The gap therefore widens with the amount of rote structure, which is exactly the heavy Zipfian tail of collocations.

The visual system uses this split. It counts the bulk and learns only the residual. By `aware_gain_le`, everything the network must learn on top of the memory is bounded by the memory's local misfit plus the page information, $\mathrm{KL}(p(\cdot\mid L)\|q_0)+I(Y;D\mid L)$. The measured residual is small: 5.334 → 4.849 nats (v3), against roughly 11.7 nats from a uniform distribution to the memory. [Infini-gram](https://arxiv.org/abs/2401.17377) reports the same phenomenon at scale: interpolating an unbounded n-gram with a neural model cuts perplexity by up to 73 %.

**The multiplier depends on Q.** A count memory plateaus, while a transformer keeps improving with compute. So M(Q) is large at quality levels the memory reaches cheaply and shrinks, or inverts, beyond them. A credible 1,000× must name its Q.

**Measured (E3), at Q = v2's quality:**
* A standard 17.8 M-parameter token transformer was given 1×, 4× and 16× v2's 224 s CPU fitting time.
* At 16× it reaches 17.09 % top-1 and 5.361 nats, against v2's 22.27 % and 4.870. **The compute multiplier is above 16×.**
* Its deficit is widest on words absent from the history (5.06 % vs 8.95 %), the rote tail that H1′ says counting stores cheaply.
* The saving is paid for in storage: 2.15 GB of counts against 71 MB of weights.
* The transformer is still improving by about 0.5 nats per 4×, so the protocol licenses no number larger than 16×.

## Source 3: exact identity gives one-shot binding (samples)

A glyph reader can test whether two runs are the same word by exact pixel equality, with no learning. Any predictor built only from such equality tests commutes with every renaming of the page (`induction_equivariant`). So an induction cache that copied a referent copies the renamed referent after an edit (`induction_rebinds`). A fixed table indexed by the recent runs cannot (`table_cannot_follow_rename`). In-context binding thus costs zero parameters and zero training examples, while an embedding model must *learn* to copy, as induction heads do (Olsson et al. 2022).

**Measured (E1):**
* Referent rebinding rose from 0 to 8 of 216 pairs. The blind twin and every earlier arm stayed at 0.
* LAMBADA test exact final words rose from 70 to **401** of 5,153.
* Overall log-loss reached the best value so far, 4.849 nats.

## Source 4: long-range structure needs a growing memory

Mutual information between distant parts of natural text decays as a power law (Lin & Tegmark 2017), and the bipartite information grows as a power of the length ([L²M, NeurIPS 2025](https://arxiv.org/abs/2503.04725)). Any history state must therefore grow at least that fast. A fixed recurrent summary cannot keep up; a page memory and a pointer, which grow with the page, can. That is why the pointer and the induction cache, rather than a larger fixed state, moved LAMBADA.

## The verdict on 1,000×

| Cost type | Measured multiplier at matched quality | What would have to hold for 1,000× |
|---|---|---|
| Lexical parameters | **173×** (V = 119,507), quality better | V ≳ 690,000 types at d = 96; quality must still match at that V |
| Whole-model parameters | **31.9×**, quality better | lexicon-dominated models, for example large multilingual or historical vocabularies |
| Training compute vs a standard transformer (CPU wall clock) | **> 16×** at Q = 22.27 % / 4.870 nats, with 30× more stored bytes (2.15 GB vs 71 MB) | the transformer must need 1,000× the compute for the same Q; plausible only at Q the memory reaches, and untested beyond 16× |
| Training compute, Chinese, at the count system's quality (CPU-seconds) | pending: a 77 CPU-second count system reaches 5.86 bits per character, and a one-pass transformer 7.67 ([E14](counts_cache_induction_result.md)); the ten-pass transformer run (E11b) decides the multiplier | the transformer must fail to reach 5.86 within about 23 passes |
| Information (clean print) | **none possible** (theorem) | lossy transcription: specimens, unseen glyphs, handwriting |

On present evidence, a thousandfold is available in one well-defined sense: **lexical parameters, as the vocabulary grows into the hundreds of thousands of types.** That follows from treating the lexicon as a function of pixels, and it is measured at the smaller scale here. It is not available in information. The compute ratio is measured only as a lower bound, above 16×, and it depends on the quality level and on paying for storage. Meaning, as tested by premise reversal (COPA), has not appeared in any arm.

## Insights from other fields used here

| Field | Correspondence | Used for |
|---|---|---|
| Thermodynamics of information | recording is cheap; work extracted from a measurement ≤ kT·I (Sagawa–Ueda) | storage/compute split; page-use ≤ I(Y;D\|L) |
| Statistical physics, criticality | power-law mutual information | growing page memory, not a fixed state |
| Group theory | equivariance under the renaming group | one-shot rebinding (`induction_equivariant`) |
| Neuroscience | complementary learning systems (hippocampal one-shot storage, slow neocortical learning); hippocampal indexing | count memory + induction cache + small learned correction |
| Neuromorphic engineering | content-addressable memory: exact match in O(1) | pixel-identity cache without learned embeddings |
| Linguistics | Zipf and Heaps laws | why the lexicon must be a function, and why tail memory pays |

The Riemann-hypothesis reconstruction the user pointed to (Alpöge/Claude; human-readable account by Adriazola) is a conditional, unreviewed proof programme about the zeros of ζ. I found no mathematical route from it to language-learning efficiency, and I have not used it. Its method transfers, and this project already uses it: machine-checked statements, with every unproved step named.
