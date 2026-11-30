# E14: counts, a page cache and exact-match induction, with no gradient step (registered protocol)

Registered 29 November 2026, before any code for this comparison was written.

## Why

Three results so far point at the same design:

* **Counting stores rote statistics in one pass.** A character 4-gram memory built in seconds beats a transformer trained for 1,141 s on the same Chinese text: 6.08 against 7.67 bits per character ([E11](zh_counts_plus_pixels_protocol.md)).
* **Exact identity binds without learning.** A predictor built only from equality tests follows a renaming exactly (`induction_rebinds`). In English, the induction cache lifted LAMBADA final words from 70 to 401 ([E1](ptlm_v3_efficiency_result.md)).
* **A mixture never loses much to its best component.** For weights $w$ on distributions $q_i$, $-\log\sum_j w_jq_j(y)\le-\log w_i-\log q_i(y)$ for every $i$. (This is machine-checked alongside this protocol.)

So a system of counts plus exact-match copying needs no gradient training at all. The question is how far it gets, and how much compute a transformer needs to follow.

## The system

Each test position is predicted from the same information the E4 transformers see: at most the 63 preceding symbols of its 64-symbol window. Three exact distributions over the event space Ω are mixed:

* **$q_{\text{KN}}$:** modified Kneser–Ney of order 4 over the training stream, with a uniform floor ε, as in E11.
* **$\pi$, the page cache:** the earlier symbols of the window, weighted by recency $\rho^{\text{distance}-1}$.
* **$\iota_k$, exact-match induction:** take the longest $k\in\{3,2,1\}$ for which the last $k$ symbols occurred earlier in the window. $\iota_k$ is the empirical distribution of what followed those occurrences.

The mixture is $q=(1-\gamma_k-\eta_k)\,q_{\text{KN}}+\gamma_k\,\pi+\eta_k\,\iota_k$. Its seven weights depend only on the match length $k\in\{0,1,2,3\}$, with $\eta_0=0$.

**Fitting.** There is no gradient step and no neural network.
* The weights are fitted by expectation–maximisation on the development stream, which is outside the counts.
* ε is chosen from {10⁻⁶, 10⁻⁵, 10⁻⁴, 10⁻³} and ρ from {1, 0.98, 0.95, 0.9}, on the same development stream.

## Data

* **Chinese:** the E4/E11 streams (2²³ training characters, 2¹⁸ development, 2¹⁸ test; Ω of 22,298).
* **Sumerian cuneiform:** the E13 streams (2²² training symbols, 2¹⁸ development, 2¹⁸ test; Ω of 1,242).

## Endpoints

On each script's 262,144 test targets:

1. Bits per symbol of the full system, of $q_{\text{KN}}$ alone, and of the two ablations (cache only, induction only). Overall, and by training-count bin.
2. Paired differences against $q_{\text{KN}}$ alone, with the article or tablet bootstrap.
3. **Cost in CPU-seconds:** the memory build plus the weight fitting, as process CPU time.
4. **Compute multiplier against a transformer, in CPU-seconds.**
   * *Chinese:* the first pass of the ten-pass table transformer ([E11b](zh_long_transformer_protocol.md)) whose test bits per character are at or below this system's. The multiplier is that run's cumulative training CPU-seconds divided by this system's CPU-seconds. If no pass reaches it, report "> (all ten passes' CPU-seconds) / (this system's CPU-seconds)" and nothing larger.
   * *Cuneiform:* the same, against the E13 table transformer at its registered checkpoints.
5. Storage: the memory's bytes against the transformer's parameter bytes, reported beside every multiplier.

## Decision

* **Exact identity pays at the symbol level** if the full system minus $q_{\text{KN}}$ has an upper bound below 0 overall, in both scripts.
* The multiplier is reported as measured, as a bracket or a lower bound, for this quality level only.

There is no other component, no retuning on test and no rerun.

## Addendum E14b: how the count system grows with history length (registered 29 November 2026, before any code for it)

E14 gave every target at most the 63 preceding symbols of its window, to match the transformers' information. The count system's cost per symbol grows only linearly with the history it searches, while a transformer's grows quadratically. This addendum measures what a longer history buys.

* **History:** each target is predicted from the previous $L$ symbols of the stream, for $L\in\{64, 256, 1024, 4096\}$. The history may cross article or tablet boundaries, since everything in it precedes the target.
* **Kneser–Ney context:** the true previous three symbols of the stream.
* **Fitting:** as in E14. The seven weights, ε and ρ are fitted by EM and grid search on the development stream, separately for each $L$.
* **Endpoints:** test bits per symbol against $L$ for both scripts, the paired difference between $L=4096$ and $L=64$ (article or tablet bootstrap), and the inference CPU-seconds per $L$.
* **Reading:**
  * If the bits keep falling with $L$, a growing page memory pays, as the power-law decay of mutual information in text predicts.
  * A transformer given the same information would need a window $L/64$ times longer.
* The $L=64$ row here differs from E14's main result. Here every target has a full 64-symbol history, while E14's window gives 0 to 63.

## Addendum E14c: the count memory's learning curve (registered 30 November 2026, before any code for it)

E14 and E11b ask how much compute a transformer needs to reach the count system's quality. The reverse question is how little the count memory needs to reach the transformer's quality.

* **Count memories:** modified Kneser–Ney of order 4 (as E11) built from the first 2¹⁸, 2¹⁹, 2²⁰, 2²¹, 2²² and 2²³ characters of the Chinese training stream. The floor ε is chosen on the development stream for each size. Each build's process CPU-seconds are recorded.
* **Evaluation:** the same 262,144 test targets and the same within-window context as E11.
* **Transformer points:** the E4 table transformer's own checkpoints after the same numbers of training characters (one pass, 2¹⁸ to 2²³), and the ten passes of E11b. E4 recorded wall-clock time only, so its checkpoints are placed on the CPU-second axis at E11b's measured training CPU-seconds per update for the same model and batch.
* **Endpoints:**
  * *Data multiplier at the transformer's one-pass quality:* the smallest count memory whose test bits are at or below the transformer's after 2²³ characters. The multiplier is 2²³ divided by that memory's training size. If even the 2¹⁸ memory is better, report "> 32×" and nothing larger.
  * *Compute multiplier at the same quality:* the transformer's CPU-seconds for one pass, divided by that memory's build CPU-seconds, with the same lower-bound rule.
  * The full frontier: test bits against CPU-seconds for both families.
* The cuneiform analogue uses the E13 streams (2¹⁷ to 2²² symbols) against the E13 table transformer's checkpoints.

These multipliers hold at the *transformer's* quality level. Together with the E14 multipliers at the count system's level they bracket how the ratio depends on quality.

## Addendum E14d: longest-match induction (registered 30 November 2026, before any code for it)

**Observed.** In E14 the gain grows with the length of the exact match (3 symbols: 5.53 → 4.28 bits in Chinese), but all matches of three or more symbols share one weight. In E14b a longer history stopped helping, and on cuneiform it hurt; that induction weighs every earlier match equally, however old.

**One bounded change to the induction expert:**
* **Match length up to 12.** The expert uses the longest earlier occurrence of the last $k$ symbols, for $k$ up to 12. The mixture weights depend on the match-length class: 0, 1, 2, 3, 4, 5–6, 7–9 or 10–12.
* **Recency.** Among the longest matches, the $r$-th most recent gets weight $\lambda^{r}$, with $\lambda\in\{1, 0.5, 0\}$ chosen on the development stream. $\lambda=0$ uses the most recent match only.

Everything else is E14: the Kneser–Ney memory, the cache, EM for the weights, the grids for ε and ρ, and no gradient step.

**Two settings:**
* the E14 setting, where each target sees at most the 63 preceding symbols of its window (the transformers' information);
* a sliding history of 1,024 symbols, as in E14b.

**Endpoints:** test bits per symbol in both scripts and both settings; paired differences against E14 (window) and against E14b at $L=1024$ (sliding), with the article or tablet bootstrap; the weight-fitting and inference CPU-seconds.

**Decision:** adopt longest-match induction if its paired difference from E14 has an upper bound below 0 in the window setting, in both scripts. Otherwise keep E14.
