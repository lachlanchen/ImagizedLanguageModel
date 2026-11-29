# E15: the complete Chinese model, a pixel correction on the count system (registered protocol)

Registered 29 November 2026, after E14 and before any code for this comparison was written.

## Where things stand

On the same 2²³ training characters and 262,144 test characters of Chinese Wikipedia:

| System | Test bits per character | Cost |
|---|---:|---|
| Table transformer T, one pass ([E4](ilm_etymology_protocol.md)) | 7.667 | 1,141 s of training on 3 threads |
| 4-gram modified Kneser–Ney counts ([E11](zh_counts_plus_pixels_protocol.md)) | 6.078 | 14 CPU-seconds |
| Counts + T, best mixture (E11) | 5.988 | both of the above |
| Counts + page cache + exact-match induction ([E14](counts_cache_induction_protocol.md)) | **5.860** | **77 CPU-seconds, no gradient step** |

The count system has no model of anything beyond three characters of local context and exact repetition. A neural reader can add topic and syntax. By `aware_gain_le`, what it can add is bounded by the count system's local misfit plus the information in the window.

## One bounded change

**A multiplicative correction (tilt) on the E14 system:**

$$q(y)\;\propto\;b(y)\,e^{r(y)},\qquad r(y)=\langle h,e(y)\rangle+\beta(y).$$

* **Base $b$:** the frozen E14 mixture (counts, cache and induction, with E14's fitted weights, ε and ρ), computed exactly over all 22,298 characters at every position.
* **Reader:** $h$ is the state of the E4 transformer body (width 128, 4 layers, 64-character windows) reading the preceding characters.
* **Lexicon:** $e$ and $\beta$ come from the tied lexicon of the arm.
* **Normalisation:** exact over Ω. The model starts at the base, since $r\approx0$ at initialisation.

**Arms.** Only the lexicon differs:
* **KT:** the E4 table lexicon. Unseen characters share its unknown row, whose mass is spread in proportion to the base.
* **KG:** the E4 glyph lexicon, a function of Noto Sans CJK cells.

**Training, identical in both arms:**
* 1,024 updates of 32 windows, which is 2²¹ targets, an eighth of the E4 schedule;
* AdamW at 10⁻³ with a 200-update warm-up, betas (0.9, 0.98), weight decay 0.01, clipping at 1.0;
* seed 20261129, 3 threads, the E4 window order.

**Checkpoints:** the model is evaluated after 256, 512 and 1,024 updates.

## Endpoints

On the same 262,144 test targets:

1. Bits per character at each checkpoint, overall and by training-count bin.
2. Paired differences at 1,024 updates (article bootstrap): KT − E14, KG − E14 and KG − KT.
3. **Cost in CPU-seconds:** E14's 77, plus the process CPU time of training. That includes building the base for every batch, and excludes evaluation.
4. **Compute multiplier against the ten-pass table transformer** ([E11b](zh_long_transformer_protocol.md)), in CPU-seconds. For each arm and checkpoint, find the first pass of that run whose test bits per character are at or below the arm's. The multiplier is that run's cumulative training CPU-seconds divided by the arm's CPU-seconds. If no pass reaches it, report "> (ten passes' CPU-seconds) / (arm's CPU-seconds)" and nothing larger.
5. Storage: the memory's 307 MB plus the arm's parameters, against the transformer's parameters.

## Decision

* **The pixel correction adds to the count system** if KG − E14 has an upper bound below 0 overall.
* **Pixels against a table inside the hybrid:** KG − KT overall and by bin, reported without a threshold. The theory's prediction (`shape_information_bound`): pixels win on unseen and rare characters, and the difference fades on frequent ones.
* **Abandon the neural correction at this scale** if neither arm's difference from E14 has an upper bound below 0.

There is no checkpoint selection, no change of criteria and no rerun.
