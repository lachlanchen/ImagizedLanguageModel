# PTLM v2: a page pointer inside the base measure (registered protocol)

Registered 29 November 2026 after the [v1 result](ptlm_v1_result.md) and before any v2 fitting. v1 remains frozen and its failed decision stands.

## Observed failure and the one bounded change

In v1, a multiplicative correction of the visual-run memory beat the count rule overall (21.7 % vs 19.5 %). But it could not lift rare page words: on LAMBADA, present targets kept base log-mass between −8 and −19, and 0/281 rare referents were written. A tilt reweights only the support the base already gives (`tilt_support`).

**Change:** put a learned page pointer into the base measure:

$$b_\theta(y\mid L,D)=(1-\varepsilon-\gamma_\theta)\,q_0(y\mid L)+\gamma_\theta\,\pi_\theta(y\mid L,D)+\varepsilon\,s(y),$$

* $\gamma_\theta=\sigma(w_\gamma^\top h+c)$ is a learned gate, initialised near 0.1.
* $\pi_\theta(y)=\sum_{p:\,x_p=y}\alpha_p$ is pointer attention from the reader state $h$ over the history positions (page and earlier segment runs, causal; runs the writer wrote itself are excluded). An attention sink absorbs mass when no position fits.

The restricted tilt $q\propto b_\theta e^{r}$ on the same candidate set C is unchanged, as are every feature, the data, the split, the schedule (2 epochs, batch 32, AdamW 2×10⁻³, seed 20261129), the arms (aware, and blind with the same donor pages) and the evaluator.

## Corrected endpoints

v1 showed that restricting the comparison to absent *outcomes* penalises any predictor that correctly expects copying. v2 therefore measures absent words by conditioning the *prediction*:

$$\ell_{\text{abs}}=-\log\frac{q(y^\star)}{1-\sum_{y\in H}q(y)}\quad\text{for targets } y^\star\notin H,$$

where H is the true history (page plus earlier segment runs). This asks how well the model ranks the right word among words not on the page. Every interval is a book bootstrap: 64 books, 2,000 resamples, 95 %.

1. **Page use (theorem quantity):** all-target log-loss of C2 minus B2.
2. **Absent-word evidence from the page:** $\ell_{\text{abs}}$ of C2 minus B2 on absent targets.
3. **Absent words against counts:** absent-target exact match of B2 against the count rule, together with exact match among non-history candidates.
4. All v1 secondary endpoints, unchanged: exact all/absent/present, κ, self-fed 3 runs, free writing, referent edits, Balanced COPA, LAMBADA test and the released writer.

## Decision rules (fixed now)

**Success** requires all of:
* endpoint 1 lower bound > 0.02 nats;
* endpoint 2 lower bound > 0;
* B2 at least as good as the count rule on all-target and on absent-target exact match (point estimates);
* teacher-forced κ for B2 > 1.

**Context-dependent meaning:**
* Referent edits: B2 both-correct > C2 both-correct, and B2 both-correct at least 10 % of pairs.
* COPA: reported without threshold.

**Abandon the pointer-plus-tilt objective as the route to absent-word meaning** if the endpoint-2 upper bound is below 0. The next change is then to the representation (entity and state tracking).

There is no checkpoint selection, no change of criteria and no seed reruns unless every arm is rerun and all runs are reported.
