import IlmTheory.Counts

/-!
# Why counting is cheap and gradient learning is slow on the tail

* `counts_sufficient` : two corpora with the same counts give every model that
  scores events one by one (every n-gram model) the same log-likelihood. The
  counts are a sufficient statistic, computed in one pass.
* `count_mle` : the relative frequencies are the exact maximum-likelihood
  solution. No iteration is needed to find the optimum.
* `error_le_max` : in gradient descent on logits the error at a word is at most
  `max p q`, so a rare word that is not over-predicted has a small gradient.
* `steps_lower_bound` : if each step moves a logit by at most `η · f`, moving
  it by `Δ` takes at least `Δ / (η f)` steps. With `table_local` (a table's
  logit moves only by its own error) this is the relaxation time of the Zipf
  tail under plain gradient descent: it grows like `1 / f`.

Counting records every occurrence at the same cost whatever its frequency.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

/-- **Counts are sufficient.** Equal counts give equal totals of any per-event score. -/
theorem counts_sufficient {α : Type*} [DecidableEq α] (l₁ l₂ : List α)
    (h : ∀ x, l₁.count x = l₂.count x) (f : α → ℝ) : (l₁.map f).sum = (l₂.map f).sum :=
  ((List.perm_iff_count.2 h).map f).sum_eq

/-- **The relative frequencies are the exact optimum.** For counts `c` with total
`N > 0`, no sub-distribution `θ` has a larger log-likelihood `∑ c log θ` than `c / N`. -/
theorem count_mle {ι : Type*} [Fintype ι] (c θ : ι → ℝ) (N : ℝ) (hc : ∀ i, 0 ≤ c i)
    (hN : 0 < N) (hsum : ∑ i, c i = N) (hθ : ∀ i, 0 < θ i) (hθ1 : ∑ i, θ i ≤ 1) :
    ∑ i, c i * Real.log (θ i) ≤ ∑ i, c i * Real.log (c i / N) := by
  have hp : ∀ i, 0 ≤ c i / N := fun i => div_nonneg (hc i) hN.le
  have hp1 : ∑ i, c i / N = 1 := by rw [← Finset.sum_div, hsum, div_self hN.ne']
  have hg := gibbs (fun i => c i / N) θ hp (fun i => (hθ i).le) (fun i _ => hθ i) hp1 hθ1
  unfold kl at hg
  have key : ∀ i, c i / N * Real.log (c i / N / θ i) =
      (c i * Real.log (c i / N) - c i * Real.log (θ i)) / N := by
    intro i
    rcases (hc i).lt_or_eq with h | h
    · rw [Real.log_div (div_pos h hN).ne' (hθ i).ne']; ring
    · rw [← h]; simp
  simp only [key] at hg
  rw [← Finset.sum_div, Finset.sum_sub_distrib] at hg
  have := mul_nonneg hg hN.le
  rw [div_mul_cancel₀ _ hN.ne'] at this
  linarith

/-- The gradient error at a word is at most the larger of its true and predicted mass. -/
theorem error_le_max (p q : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q) : |p - q| ≤ max p q := by
  rw [abs_le]
  constructor
  · have := le_max_right p q; linarith
  · have := le_max_left p q; linarith

/-- **Relaxation time of a rare word.** If every step moves a logit by at most
`η · f`, then after `n` steps it has moved by at most `n · η · f`. -/
theorem steps_lower_bound (r : ℕ → ℝ) (η f : ℝ) (n : ℕ)
    (hstep : ∀ k, k < n → |r (k + 1) - r k| ≤ η * f) : |r n - r 0| ≤ n * (η * f) := by
  induction n with
  | zero => simp
  | succ m ih =>
    have h1 := ih fun k hk => hstep k (Nat.lt_succ_of_lt hk)
    have h2 := hstep m (Nat.lt_succ_self m)
    calc |r (m + 1) - r 0| = |(r (m + 1) - r m) + (r m - r 0)| := by ring_nf
      _ ≤ |r (m + 1) - r m| + |r m - r 0| := abs_add _ _
      _ ≤ η * f + m * (η * f) := add_le_add h2 h1
      _ = ((m + 1 : ℕ) : ℝ) * (η * f) := by push_cast; ring

end IlmTheory
