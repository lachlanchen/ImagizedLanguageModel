# Etymology in pixels: registered protocol for E4 (Chinese components) and E5 (English morphology)

Registered 29 November 2026, before any code for these comparisons was written and before any model was fitted. It follows the [E1–E3 result](ptlm_v3_efficiency_result.md), which measured that a pixel lexicon is 173× smaller than a token table at matched quality on English (E2). That test cannot tell *why* pixels help. Two questions follow:

* Does a lexicon computed from pixels transfer statistics between characters that share components (radicals and phonetic parts), as etymology says it should?
* Where in the vocabulary does the English advantage live?

## The theory being tested

With a tied lexicon, a context state $h$ gives each character logit $s(c)=\langle h,e(c)\rangle$ and loss $-\log q(y)$, with $q=\mathrm{softmax}(s)$. The backward signal at every character is $g(c)=q(c)-\mathbb 1[c=y]$.

* **Table lexicon.** $e(c)$ is a free row. A gradient step moves row $c$ only along $h$, by an amount set by $g(c)$. Rows never exchange information, so a character seen $n$ times learns from $n$ examples.
* **Pixel lexicon.** $e(c)=f_\theta(\mathrm{img}(c))$. A step on $\theta$ changes every logit at once, to first order by
  $$\Delta s(c)=-\eta\sum_{c'}K_h(c,c')\,g(c'),\qquad K_h(c,c')=\big\langle \partial_\theta\langle h,f_\theta(c)\rangle,\ \partial_\theta\langle h,f_\theta(c')\rangle\big\rangle .$$
  For a table, $K_h$ is diagonal. For pixels, $K_h$ couples characters whose images share parts. A character therefore also learns from the examples of its visual relatives.
* **Unseen characters.** A table can only spread its unknown-row mass uniformly over unseen characters. Any prior $\pi$ over them gains exactly $\mathrm{KL}(p_{\text{unseen}}\|u)-\mathrm{KL}(p_{\text{unseen}}\|\pi)$ nats on those targets. That gain is positive precisely when the pixels rank unseen characters better than uniform.

These statements are proved in Lean (`Dynamics.lean`, added alongside this protocol) in finite form. They are not themselves results about Chinese.

## E4: Chinese characters, pixel lexicon against table

**Data.**
* Source: Chinese Wikipedia, `wikimedia/wikipedia` 20231101.zh, shard 0000. It has 230,792 articles; sha256 `853ddf4a…6c8e56`.
* Text is used as given: mixed Simplified and Traditional, with no conversion.
* Split: each article goes to the test pool if `int(sha256("e4/" + id)[:8], 16) % 100 == 0`, otherwise to the training pool.
* Training stream: the training articles in shard order, joined with a newline, truncated to the first **2²³ = 8,388,608 characters**.
* Test: the first 2¹⁸ = 262,144 characters of the test articles, in the same way.
* Both are cut into windows of 65 characters. Inputs are the first 64 and targets the last 64, so each target is predicted from up to 63 preceding characters in its window.

**Event space Ω, the same for every arm:**
* all 20,992 characters of CJK Unified Ideographs U+4E00–U+9FFF;
* every other character that occurs in the training stream;
* one OTHER symbol for any test character outside these two sets.

Every arm gives an exact probability to every element of Ω.

**Glyph images.** Each character of Ω is rendered once:
* Noto Sans CJK SC Regular, the system font, with its sha256 recorded;
* a 32×32 grayscale cell, centred.

Newline, space and OTHER get fixed synthetic cells. Characters the font lacks render as its missing-glyph shape; they are counted and reported.

**Radical labels.** The Kangxi radical of each CJK character comes from Unihan `kRSUnicode` (UCD latest; zip sha256 `4c93ea9c…63d43e`). The first-level components come from cjkvi-ids (`ids.txt`, sha256 `bfc70a8c…c5c6a6`), using the first listed decomposition with source tags removed. **No arm except E sees these labels**; they are used only to score.

**Body, identical in all arms.**
* Causal transformer: width 128, 4 layers, 4 heads, feed-forward 512, pre-norm, learned positions, no dropout.
* The lexicon is tied: the input vector of character $c$ is $e(c)$, and its output logit is $\langle h,e(c)\rangle+b(c)$.

**Arms.** Only the lexicon $e(c)$ and the bias $b(c)$ differ.

| Arm | Lexicon | Bias |
|---|---|---|
| **T**: table | one learned row per character seen in training, plus one UNK row; UNK's probability is spread uniformly over the unseen characters of Ω | table |
| **G**: glyph | $f_\theta(\mathrm{img}(c))$ for every c ∈ Ω: a 4×4-patch convolution, a 3×3 convolution and a linear map; parameters independent of \|Ω\| | an extra output of $f_\theta$ |
| **GT**: glyph + table residual | $f_\theta(\mathrm{img}(c))+t(c)$, with $t$ a zero-initialised row for seen characters; unseen characters use $f_\theta$ alone | pixel bias + table residual |
| **E**: symbolic etymology | for CJK characters, a sum of a Kangxi-radical row, rows for the first-level IDS components and a row for the IDS operator; atomic characters use one component row; non-CJK characters use a table row | the same decomposition |

**Training, identical in all arms.**
* The same windows in the same order (seed 20261129), each window seen once: 4,096 updates of 32 windows, 2²³ targets.
* AdamW at 10⁻³, betas (0.9, 0.98), weight decay 0.01.
* A 200-step linear warm-up, then a constant rate.
* Gradient clipping at 1.0; 3 CPU threads.

Every arm is evaluated after 2¹⁸, 2¹⁹, 2²⁰, 2²¹, 2²² and 2²³ training targets. Run order: T, G, GT, E.

**Endpoints**, all on the 262,144 test targets with the exact softmax over Ω:
1. Bits per character over all targets, at every checkpoint.
2. Bits per character by the target's count in the 2²³-character training stream: 0 (unseen), 1–9, 10–99, 100–999 and ≥ 1,000.
3. **Radical log-loss**, for CJK targets with a Kangxi radical: $-\log_2\sum_{c\in\Omega:\,R(c)=R(y)}q(c)$, overall and by the same bins. This tests whether the model knows the right *family* of the next character.
4. **Data multiplier**, measured for G and GT separately. At each checkpoint $N$, $N_T$ is the training size at which T reaches the arm's all-target bits per character, by log-linear interpolation of T's curve, and $M=N_T/N$. If T does not reach that value by 2²³, report "> 2²³/N" and nothing larger.
5. Parameter counts, lexical and total.

Intervals are 95 % article-bootstrap intervals over the test articles (2,000 resamples), for paired differences at 2²³.

**Theory predictions, stated before fitting:**
* G beats T on unseen characters by a wide margin, and on characters seen 1–9 times.
* T catches up on frequent characters (≥ 1,000).
* The data multiplier is above 1 at small N and shrinks as N grows. The advantage is a tail effect, not a constant factor.
* The radical log-loss of G is below T's on rare and unseen characters.

**Decision rules.**
* *Success of the pixel lexicon:* the upper bounds of G − T bits per character are below 0 on all targets, on unseen targets and on 1–9 targets.
* *Etymology from pixels:* the upper bound of G − T radical log-loss is below 0 on unseen and 1–9 targets.
* *Abandon the claim that pixels carry transferable component structure in Chinese* if neither the unseen nor the 1–9 bin has an upper bound below 0, for bits per character or for radical log-loss.
* E against G is reported without a threshold:
  * E ≥ G on the rare bins would mean explicit etymology is enough and pixels add nothing beyond it;
  * G close to E would mean pixels recover etymology without labels;
  * GT against T is the practical question, whether pixels improve a table model.

**Ceilings.** At most 3 h of wall clock per arm and 8 GB of memory. All checkpoints and arms are reported. There is no checkpoint selection, no change of criteria and no seed reruns unless every arm is rerun and reported.

## E5: English morphology in the frozen E2 comparison

This is a diagnostic on frozen evidence. Nothing is fitted.

* **Data:** the per-target arrays of glyph v2 and its token twin (`references/evidence/ptlm_v2*/teacher_forced.npz`), 89,088 held targets.
* **Frequency bins:** the target's unigram count in the 39.1 M-run visual memory: 1–9, 10–99, 100–999, 1,000–9,999 and ≥ 10,000.
* **Morphology:** a target is an *inflected form of a more frequent lemma* if UniMorph English (`unimorph/eng`) lists it as a form of a different lemma whose memory count is at least 10× its own.
* **Endpoint:** paired token − glyph log-loss with the same book bootstrap, by frequency bin, and inside the 1–99 bins by inflected-form status.
* **Prediction:** the glyph advantage concentrates on rare targets and on inflected forms of frequent lemmas, because shared spelling gives a shared code.
