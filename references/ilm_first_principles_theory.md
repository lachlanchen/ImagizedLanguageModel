# Language is image: a first-principles theory of imagized language modelling

**Status.** Theory written on 29 November 2026. Statements in `code` font are machine-checked in Lean 4 ([`formal/ilm_theory`](../formal/ilm_theory/): 111 results, 73 central ones audited, no `sorry`). Measured statements cite registered experiments:
* [E4/E5 protocol](ilm_etymology_protocol.md)
* [E11](zh_counts_plus_pixels_protocol.md)
* [E12](ilm_first_principles_protocol.md)

Everything else is labelled as hypothesis.

## 0. The object

A page is an image $I=R_g(T)$ of a text $T$. The rendering $R_g$ depends on a **form** $g$: typeface, script and historical stage. For Chinese the stages are oracle bone, bronze, seal, clerical and regular script, and Traditional or Simplified. An imagized language model reads $I$ and writes its next symbol as an image.

There are three questions:
* what information the image carries;
* how fast it can be read;
* how a reader can discover the structure of a writing system from shapes alone.

Each has a precise answer, and the three answers differ.

## 1. Three kinds of information

### 1.1 About the next symbol: none beyond the text

If $R_g$ is injective (clean print, one form), the page and its transcription carry the same information about the next symbol, $I(Y;R_g(T))=I(Y;T)$ (`injective_no_excess`).

No reading strategy can predict better from pixels than a Bayes predictor can from the text. A visual system can only learn *more cheaply*.

Where a rendering is *not* a function of the text alone, the image carries information the transcription lacks: the scribe, the era, damage, a variant form. That is information about the *form*, and it matters for specimen tasks (`two_part_state`). It is not information about what the language will say next.

### 1.2 About how a sign behaves: the shape-information bound

Let $\theta_c$ be the parameters of sign $c$, meaning how it behaves in language: its meaning class, its sound series, its distribution. Let $S_c$ be its shape. Etymology says shape and behaviour are linked: 氵 characters concern water, and characters built on 黄 sound alike. Formally, the shape influences the text only through the sign's parameters, $S\to\theta\to Y$.

**Theorem (`shape_information_bound`, with `kl_channel_le` and `log_sum`).** For any finite parameter space, shape space and data space,
$$I(Y;S)\;\le\;I(\theta;S).$$

By `crossEntropy_eq`, a Bayes learner that sees the shapes saves exactly $I(Y;S)$ nats of log-loss on the data $Y$. The bound holds for $Y=Y^n$, the next $n$ observations, so **the total saving is bounded however much data there is, and the saving per observation is at most $I(\theta;S)/n$**.

Three predictions follow, and each was measured:

| Prediction | Measured |
|---|---|
| The gain is largest on unseen and rare signs. | E4 glyph − table: **−19.8 bits** per unseen Chinese character [−21.8, −19.2], **−3.9** for those seen 1–9 times [−5.1, −2.4]. E5: the English pixel lexicon gains **+0.19 nats** on words seen 10–999 times. |
| The gain fades with data. | E5: −0.003 nats on words seen 1,000–9,999 times, +0.017 on more frequent ones. E4: on frequent characters the pixel model is worse, for a second reason below. |
| Shapes cannot replace rote statistics. | A pixel function with $B$ bits cannot store arbitrary per-sign frequencies (`memorization_capacity`, `unmemorizable_labeling`). Pure pixels lose overall in E4 (+1.32 bits). Pixels plus counts win the tail (E11: counts + glyph − counts + table = −6.7 bits unseen, −0.57 for 1–9). |

So the "extra information" in a glyph is real, but it is information *about the model*. It is worth exactly what it saves in learning, and that saving is concentrated where data is scarce.

### 1.3 About the stream: information per visual unit

Visual units carry different amounts of information per step. Measured on this repository's data (in-context values are held-out log-loss of the best model here):

| Unit | In context (bits) | Without context (bits) | Capacity: log₂ of inventory (bits) |
|---|---:|---:|---:|
| Chinese character (one glyph, 32×32 cell) | **6.0** | 9.65 | 14.4 (22,298 signs) |
| English word shape (one run) | **7.0** | 9.85 | 16.9 (119,507 runs) |
| Sumerian cuneiform sign (SumTablets, E13) | **4.0** | 7.25 | 9.2 (591 signs in use) |
| English letter cell | **1.7** | — | 5.7 (52 letters) |

* **Cuneiform sits between the alphabet and Chinese.** A Sumerian sign carries 4.0 bits in context, measured on 262,144 test signs with a 4-gram modified Kneser–Ney memory ([E13](cuneiform_protocol.md), [evidence](evidence/e13_cuneiform/entropy.json)). That fits a logo-syllabic script whose signs often stand for syllables, in highly formulaic administrative texts. Of the 1,234 assigned cuneiform code points, 644 never occur in training, and only a pixel lexicon can give those any structured probability.
* **Logographic scripts carry more information per sign.** A Chinese glyph carries about 3.5× the information of an English letter cell. The same holds, with larger inventories, for cuneiform (several hundred signs in common use) and Egyptian hieroglyphs (several hundred common signs, thousands in all). A larger inventory raises log₂ of the inventory. By §3 of the [efficiency theory](ilm_efficiency_theory.md), it also raises the lexical parameter ratio V·d / c_glyph that a pixel lexicon saves.
* **Many signs have several readings.** A cuneiform sign can be a logogram or a syllable, and a Chinese character can have several readings. The shape then fixes the sign but not its reading, so I(reading; sign) < H(reading), and context must supply the rest. `excessRisk_eq_kl` gives the exact price of reading from the sign alone: the conditional mutual information it discards.
* **The cell is highly redundant.** A 32×32 cell has 1,024 binary pixels and carries 6 bits of information in context. The redundancy is what makes a glyph decodable under noise and form change (`separated_decodes`: distinguishable exactly when the separation exceeds 2σ).

## 2. Forms across history: one sign, many images

Let $G$ be the set of forms: typefaces, scripts and stages. Suppose the language does not care which form wrote a sign, so that $p(y\mid R_g(T))$ is the same for every $g$. Then:

* **An invariant encoder loses nothing.** An encoder that maps every form of a sign to the same vector is sufficient (`sufficient_no_excess`).
* **Evidence pools across forms.** Identical encodings receive identical gradient updates (`identical_glyphs_same_update`), so evidence from every form trains one representation. A table splits the evidence over $|G|$ rows, and a sign seen only in seal script would have to be learned from its seal-script occurrences alone.
* **Without invariance, the shared part still transfers.** By `single_example_transfer`, forms whose images share parts still exchange evidence through the tangent kernel.

**Measured (E12a, frozen models):**
* **Pixels link historical variants.** On 2,689 Simplified–Traditional pairs (语/語, 机/機), raw pixels place pairs closer than random pairs with **AUC 0.89**. The trained pixel lexicon keeps 0.73, and the table manages 0.43. The link is in the shapes; training on text weakens it a little, and a table has none.
* **Invariance is not automatic.** Rendering the same test text in a serif face, with no retraining, costs **+4.8 bits per character** overall. The loss is concentrated on frequent characters (+5.4), whose exact sans-serif pixels the encoder memorised. Unseen and rare characters slightly *improve* (−0.6, −0.9).

* **Canonicalise, then count (E12e).** A two-part reader keeps a recogniser (cell → canonical sign) apart from a language memory over canonical signs. Its loss rises by at most δ·(−log f) when the recogniser is wrong with probability δ and the memory never gives a target less than f (`canonical_reader_bound`). With no training, nearest-shape recognition gets 75.6 % of serif test characters right, and the count system then reads serif text at 7.27 bits per character against 5.86 on its training face (+1.41 [+1.25, +1.55]). That is far better than the glyph transformer's 13.82, but it misses the registered 0.5-bit bar. **The recogniser must be learned.** [E17](cross_era_protocol.md) tests that on real historical forms, from oracle bone to clerical script.

  The encoder learned shape-specific features where data was plentiful and transferable ones where it was scarce. Form invariance must be trained, as Glyce did with historical scripts ([Meng et al. 2019](https://arxiv.org/abs/1901.10125)). The registered next step trains on several forms and tests on a held-out form.

## 3. Reading faster: information per step

**Theorem (`chunk_cost`).** A reader whose cost on $n$ positions is $a\,n+b\,n^2$ (per-position work plus pairwise attention) and which reads $k\ge1$ symbols per position has its cost cut by a factor between $k$ and $k^2$.

For a fixed text the total information is fixed, $H_{\text{text}}$. The number of reading steps is $H_{\text{text}}/h$, where $h$ is the information per step. Reading *whole visual units* raises $h$:
* whole glyphs instead of strokes;
* word shapes instead of letters (≈ 4×: 7.0 against 1.7 bits);
* 2-D blocks of several glyphs.

This is the mathematical content of the intuition that visual reading is faster:
* **It is not more information.** By §1.1 there is none.
* **It is more information per step.** For a quadratic-cost reader the saving can be quadratic in the chunk size.

**People and machines differ.** For people, the information *rate* appears roughly conserved across languages:
* speech carries about 39 bits per second whatever the language ([Coupé et al. 2019](https://www.cnrs.fr/en/press/similar-information-rates-across-languages-despite-divergent-speech-rates));
* information-dense languages are spoken more slowly;
* standardised reading-speed texts in 17 languages show similar rates ([IReST, Trauzettel-Klosinski & Dietz 2012](https://www.vision-research.eu/index.php?id=641)).

So denser scripts are not read at a higher information rate by people. A machine's cost, however, scales with the *number of steps*, not with the bits per step. Denser visual units mean fewer steps for the same text, and `chunk_cost` turns that into a compute saving. The intuition that visual reading is faster is right for machines in this precise sense: fewer steps per bit, not more bits per second.

**The limits are just as precise.**
* *A table cannot chunk freely.* A table of $k$-sign units needs $|\Omega|^k$ rows: 22,298² ≈ 5×10⁸ for Chinese pairs. A pixel function of a $k$-sign patch costs the same as one for a single sign. Visual chunking needs no vocabulary of chunks.
* *Writing is not chunked by reading.* Each output decision still ranges over Ω. Factorising $q(c_1,c_2)=q(c_1\mid h)\,q(c_2\mid h,c_1)$ keeps the output exact but does not reduce its cost.

E12c measures both effects: a model that reads two Chinese characters per position.

## 4. Structure from shapes: what is in the pixels and what learning adds

The learning dynamics are where shapes become structure. One gradient step on a pixel lexicon changes every sign's logit through the lexicon's tangent kernel, $\Delta s(c)=-\eta\sum_{c'}K(c,c')\,g(c')$ (`logit_step`). After one example of target $y$, sign $c$ gains $\eta K(c,y)$ (`single_example_transfer`). A table's kernel is diagonal (`table_kernel_diag`, `table_local`).

**The radical system is in the pixels.** No radical, component or variant label is used anywhere. Controls registered after the first measurement show where the structure comes from ([evidence](evidence/e12_zh/controls.json)):

| Representation of 20,992 CJK characters | Radical from 10 nearest neighbours | Simplified–Traditional pairs closer than random (AUC) |
|---|---:|---:|
| Raw 32×32 pixels | **77.4 %** | **0.89** |
| Glyph encoder before any training | 75.4 % | 0.86 |
| Glyph lexicon after training on text | 66.0 % | 0.73 |
| Table rows (seen characters) | 5.1 % | 0.43 |
| Base rate | 5.1 % | 0.50 |

* The structure is **visible in the input**: raw pixels already group characters by radical, because a radical is a shared set of strokes.
* **Training on text does not discover it.** Training moves the vectors toward how characters *behave*, which lowers radical purity from 75 % to 66 %. That is what a language model should do.
* **A table has none of it.** It sits at the base rate, because its rows carry no shape at all.

So the right statement is not that the reader discovers radicals. A pixel reader *starts from* a representation in which etymological relatives are neighbours, and a table starts from none. That prior is the $I(\theta;S)$ of §1.2.

**The same holds for cuneiform, and there is no transfer between scripts beyond the pixels** (E13c). For 1,023 signs in 148 families named by their base sign:

| Representation | Sign family from 10 nearest neighbours |
|---|---:|
| Raw pixels | 57.8 % |
| Untrained encoder | 56.8 % |
| Encoder trained on Chinese text | 55.8 % |
| Base rate | 7.4 % |

**Learning dynamics on the trained Chinese model** (64 real test contexts):

| Test | Pixel lexicon | Table | Chance |
|---|---:|---:|---:|
| Top-12 co-gainers after one step that share the target's radical | **45.1 %** | 3.9 % | 2.1 % |
| Contexts in which same-radical signs gain relative to others | **56 / 64** | 44 / 64 | — |

The co-gainers also follow **phonetic series**: 璜 lifts 墴, 熿, 曂, 磺 and 撗, all built on the sound component 黄. Semantic radicals and phonetic components are the two halves of how most Chinese characters were formed (形声). Both appear in the learning dynamics because both are shared image parts, which is exactly what makes the kernel non-diagonal.

**Words from transitional statistics (E18).** Chinese and cuneiform do not mark word boundaries, so a visual reader must find its own units. Harris (1955) placed boundaries where the variety of possible next symbols rises, and 8-month-old infants segment speech from the same statistics (Saffran, Aslin & Newport 1996). A count memory holds exactly those statistics. On English novels with all spaces and punctuation removed, branching entropy from letter n-gram counts alone finds word boundaries at **F1 0.78** with one tuned threshold and **0.71** with a parameter-free peak rule, against 0.39 for a boundary at every gap and 0.24 for random boundaries ([protocol](word_discovery_protocol.md), [evidence](evidence/e18_word_discovery/result.json)). The test stream covers two held books, so the interval is weak.

## 4b. Why counting is cheap and the gradient is slow on the tail

Three machine-checked facts explain why a count memory reaches its quality so much sooner than a gradient learner (`Counts.lean`, `Sufficiency.lean`):

* **Counts are a sufficient statistic, computed in one pass.** Two corpora with the same counts give every per-event model the same log-likelihood (`counts_sufficient`). Counts add across corpora and do not depend on the order of the data (`count_merge`, `count_order_free`), so a memory can be built in shards, extended with the corpus of another era at the cost of that corpus alone, and never forgets (`count_monotone`).
* **The optimum is closed-form.** The relative frequencies maximise the likelihood exactly (`count_mle`). No iteration is needed.
* **Plain gradient descent is slow on rare words.** A table's logit moves only by its own error (`table_local`). That error is at most max(p, q) (`error_le_max`). A logit that moves by at most η·f per step needs at least Δ/(η·f) steps to move by Δ (`steps_lower_bound`). The relaxation time of a word therefore grows like 1/f.

**Measured on the E4 table transformer** (test bits per character, by how often the target was seen in training):

| | ≥ 1000 | 100–999 | 10–99 | 1–9 |
|---|---:|---:|---:|---:|
| Transformer after 2²⁰ training characters | 8.77 | 14.07 | 17.51 | 21.40 |
| Transformer after 2²³ (one pass) | 6.95 | 12.19 | 16.38 | 21.94 |
| Count memory (one pass, 14 CPU-seconds) | 5.53 | 9.64 | 12.11 | 15.79 |
| Gap of the transformer to the counts | 1.41 | 2.55 | 4.27 | 6.14 |

Eight times more training lowered the transformer's loss by 1.8 bits on frequent characters and not at all on the rarest. Adam rescales each parameter's step, so the theorem describes plain gradient descent exactly and Adam only in tendency; the table is the measurement.

**A learner with no gradient step** ([E14](counts_cache_induction_protocol.md)). A Kneser–Ney memory, a page cache and exact-match induction, mixed with seven weights fitted by EM (a concave problem, `mixture_loglik_concave`):

| Script | Counts alone | Count system | Gain | Cost |
|---|---:|---:|---|---:|
| Chinese (bits per character) | 6.078 | **5.860** | −0.218 [−0.312, −0.152] | 77 CPU-s |
| Sumerian cuneiform (bits per symbol) | 3.250 | **3.161** | −0.090 [−0.101, −0.079] | 67 CPU-s |

The Chinese figure is below every mixture with a trained transformer measured here (5.988).

**History length (E14b).** Given the previous L symbols of the stream, the count system's cost grows linearly with L:

| History L | Chinese (bits per character) | Cuneiform (bits per symbol) |
|---|---:|---:|
| 64 | 5.679 | 3.055 |
| 256 | 5.544 | **3.045** |
| 1,024 | **5.506** | 3.065 |
| 4,096 | 5.509 | 3.093 |

A longer history can never raise the Bayes loss (`excessRisk_nonneg`). This simple copier turns it into gains up to about 1,000 characters in Chinese, and only up to about 250 symbols on cuneiform tablets, which average about 110 symbols. Full result: [counts_cache_induction_result.md](counts_cache_induction_result.md).

## 5. The efficiency ledger

| Source | Cost type | Measured | Status |
|---|---|---|---|
| Lexicon as a function of pixels | lexical parameters | 173× (English, V = 119,507) | measured; 1,000× at V ≈ 690,000 by formula |
| | whole-model parameters | 31.9× (English) | measured |
| Shape prior on the tail | data | −19.8 bits per unseen Chinese character; a table cannot learn an unseen sign at all | measured; per-observation gain ≤ I(θ;S)/n |
| Counting instead of gradient memorisation | training compute | English: > 16× at v2's quality (E3); Chinese: a 12 s count memory beats a 1,141 s transformer by 1.6 bits per character (E11) | lower bounds; E3b (64×) and E11b (10 passes) are running |
| Exact count cutoff | storage | 7.3× smaller memory at matched quality (E6) | measured |
| Reading whole visual units | reading compute | k to k² by theorem; about 4× more information per step for word shapes than letters | E12c running |
| Information on clean print | — | none possible | theorem |

**A thousandfold.** Two entries can grow without bound:
* the lexical ratio, with vocabulary size;
* the tail saving, with the number of unseen signs.

Neither is a whole-model saving at matched general quality.

The compute ratios are measured only as lower bounds at modest quality levels. By §1.2 the shape advantage fades with data, and count memories plateau while neural models keep improving. So a uniform 1,000× at every quality level is not supported by anything measured here. A large ratio at the quality levels counting reaches cheaply is plausible, and E11b tests one directly.

## 6. Open problems

* **Meaning.** Premise-reversal tests (Balanced COPA) are at chance in every arm.
* **Ancient forms.** Oracle-bone and seal-script reading needs multi-form training and fonts or images of those scripts. Zero-shot transfer even to a serif face fails on frequent signs.
* **Polyvalent signs.** Reading cuneiform and hieroglyphic signs needs context models for multiple readings. The theory gives the price (`excessRisk_eq_kl`). There are no experiments on those scripts here.

## References

* Chai et al. [Autoregressive Pre-Training on Pixels and Texts (PixelGPT)](https://arxiv.org/abs/2404.10710), 2024.
* Tai et al. [PIXAR: Auto-Regressive Language Modeling in Pixel Space](https://arxiv.org/abs/2401.03321), 2024.
* Rust et al. Language Modelling with Pixels (PIXEL), ICLR 2023.
* Meng et al. [Glyce: Glyph-vectors for Chinese Character Representations](https://arxiv.org/abs/1901.10125), NeurIPS 2019.
* Dai & Cai. [Glyph-aware Embedding of Chinese Characters](https://arxiv.org/pdf/1709.00028), 2017.
* [GlyphCRM](https://arxiv.org/pdf/2107.00395), 2021.
* Gong. [MiniMind](https://github.com/jingyaogong/minimind): small GPT bodies (RMSNorm, SwiGLU, RoPE) with a small vocabulary.
* Clarke & Barron. Information-theoretic asymptotics of Bayes methods, IEEE Trans. Inf. Theory, 1990 (Bayes redundancy as mutual information).
* Cover & Thomas. Elements of Information Theory, 2006.
* Coupé, Oh, Dediu & Pellegrino. Different languages, similar encoding efficiency: comparable information rates across the human communicative niche. *Science Advances* (2019).
* Trauzettel-Klosinski, Dietz et al. Standardized assessment of reading performance: the new International Reading Speed Texts IReST. *IOVS* (2012).
