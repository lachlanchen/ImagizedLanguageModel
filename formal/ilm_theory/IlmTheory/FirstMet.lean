/-
What a shorter context should count.

A view of a longer context answers from its own counts where it has met the answer in that context, and leans on
the view of the shorter context where it has not (`IlmTheory.Parent`). The shorter view is therefore consulted
about the answers that come at contexts new to the longer view, and hardly about the others. Which rate should it
hold? Not the rate of all the answers that followed the shorter context: an answer met a thousand times after one
longer context only is frequent, and it is still unlikely in a new context. The rate that fits the answers at new
contexts best is the rate of those answers themselves, the rate of first occurrences. This is the observation
behind Kneser and Ney's smoothing of word counts (1995) and behind update exclusion in prediction by partial
matching; here it is stated for one yes-or-no question, which is all a learner that codes a sign as a path of
questions needs.

At one question, let the answers at contexts new to the longer view be `k` yes and `l` no, and let `K` more yes and
`L` more no come at contexts the longer view had met.

* `first_rate_best`: among fixed rates, `k / (k + l)` fits the answers at new contexts best.
* `allRate_eq_first_iff`: the rate of all answers equals it exactly when returns come in the same proportion as
  first occurrences.
* `allRate_no_le`, `fit_allRate_le`: yes returning at contexts already met drives the all-answers rate of no toward
  nothing, and with it the fit of that rate to the answers at new contexts.
* `fit_first_ge`: the rate of first occurrences never fits them worse than one bit an answer, whatever returns.
* `all_rate_arbitrarily_worse`: so the all-answers rate can be worse on new contexts by any amount.
-/
import Mathlib
import IlmTheory.SpanEnd

namespace IlmTheory.FirstMet

/-- The log-probability that a fixed rate `β` of yes gives `k` yes and `l` no. -/
noncomputable def fit (k l β : ℝ) : ℝ := k * Real.log β + l * Real.log (1 - β)

/-- The rate of all answers, when beside the `k` yes and `l` no at new contexts `K` more yes and `L` more no came
at contexts met before. -/
noncomputable def allRate (k l K L : ℝ) : ℝ := (k + K) / (k + K + l + L)

/-- Among fixed rates, the rate of the answers at new contexts fits those answers best. -/
theorem first_rate_best (k l β : ℝ) (hk : 0 < k) (hl : 0 < l) (h0 : 0 < β) (h1 : β < 1) :
    fit k l β ≤ fit k l (k / (k + l)) := by
  unfold fit
  have h := IlmTheory.SpanEnd.shown_rate_best k l β hk hl h0 h1
  have hs : k + l ≠ 0 := by positivity
  have e : 1 - k / (k + l) = l / (k + l) := by field_simp
  rw [e]
  exact h

/-- The rate of all answers is the rate of first occurrences exactly when returns come in the same proportion. -/
theorem allRate_eq_first_iff (k l K L : ℝ) (hk : 0 < k) (hl : 0 < l) (hK : 0 ≤ K) (hL : 0 ≤ L) :
    allRate k l K L = k / (k + l) ↔ K * l = L * k := by
  unfold allRate
  have h1 : k + K + l + L ≠ 0 := by positivity
  have h2 : k + l ≠ 0 := by positivity
  rw [div_eq_div_iff h1 h2]
  constructor
  · intro h; linear_combination h
  · intro h; linear_combination h

/-- With no returns the two rates are one. -/
theorem allRate_no_returns (k l : ℝ) : allRate k l 0 0 = k / (k + l) := by
  unfold allRate
  simp

/-- The all-answers rate lies in the unit interval. -/
theorem allRate_mem (k l K L : ℝ) (hk : 0 ≤ k) (hl : 0 < l) (hK : 0 ≤ K) (hL : 0 ≤ L) :
    0 ≤ allRate k l K L ∧ allRate k l K L < 1 := by
  unfold allRate
  have hd : 0 < k + K + l + L := by positivity
  refine ⟨by positivity, ?_⟩
  rw [div_lt_one hd]
  linarith

/-- What the all-answers rate leaves for no: at most `(l + L) / K`. Yes returning at contexts already met drives
it toward nothing. -/
theorem allRate_no_le (k l K L : ℝ) (hk : 0 ≤ k) (hl : 0 ≤ l) (hK : 0 < K) (hL : 0 ≤ L) :
    1 - allRate k l K L ≤ (l + L) / K := by
  unfold allRate
  have hd : 0 < k + K + l + L := by positivity
  rw [one_sub_div hd.ne', div_le_div_iff hd hK]
  nlinarith [mul_nonneg (add_nonneg hl hL) (add_nonneg (add_nonneg hk hl) hL)]

/-- The fit of the all-answers rate to the answers at new contexts is at most `l * log ((l + L) / K)`: it falls
without bound as yes returns at contexts already met. -/
theorem fit_allRate_le (k l K L : ℝ) (hk : 0 ≤ k) (hl : 0 < l) (hK : 0 < K) (hL : 0 ≤ L) :
    fit k l (allRate k l K L) ≤ l * Real.log ((l + L) / K) := by
  obtain ⟨_, q1⟩ := allRate_mem k l K L hk hl hK.le hL
  have hq : 0 < allRate k l K L := by
    unfold allRate
    positivity
  have hno : 0 < 1 - allRate k l K L := by linarith
  have h1 : Real.log (allRate k l K L) ≤ 0 := Real.log_nonpos hq.le q1.le
  have h2 : Real.log (1 - allRate k l K L) ≤ Real.log ((l + L) / K) :=
    Real.log_le_log hno (allRate_no_le k l K L hk hl.le hK hL)
  unfold fit
  nlinarith [mul_nonneg hk (neg_nonneg.mpr h1), mul_le_mul_of_nonneg_left h2 hl.le]

/-- The rate of first occurrences fits the answers at new contexts at least as well as one half does: never worse
than one bit an answer, whatever returns elsewhere. -/
theorem fit_first_ge (k l : ℝ) (hk : 0 < k) (hl : 0 < l) :
    -((k + l) * Real.log 2) ≤ fit k l (k / (k + l)) := by
  have h := first_rate_best k l (1 / 2) hk hl (by norm_num) (by norm_num)
  have e : fit k l (1 / 2) = -((k + l) * Real.log 2) := by
    unfold fit
    have h2 : (1 : ℝ) - 1 / 2 = 1 / 2 := by norm_num
    rw [h2, one_div, Real.log_inv]
    ring
  linarith

/-- The all-answers rate can be worse than the rate of first occurrences, on the answers at new contexts, by any
amount `M`: enough returns of yes at contexts already met do it. -/
theorem all_rate_arbitrarily_worse (k l L M : ℝ) (hk : 0 < k) (hl : 0 < l) (hL : 0 ≤ L) :
    ∃ K₀ : ℝ, ∀ K : ℝ, K₀ ≤ K → 0 < K →
      fit k l (allRate k l K L) ≤ fit k l (k / (k + l)) - M := by
  set C : ℝ := ((k + l) * Real.log 2 + M) / l with hC
  refine ⟨(l + L) * Real.exp C, fun K hK0 hK => ?_⟩
  have hlL : 0 < l + L := by linarith
  have h1 := fit_allRate_le k l K L hk.le hl hK hL
  have h2 := fit_first_ge k l hk hl
  have h3 : (l + L) / K ≤ Real.exp (-C) := by
    rw [div_le_iff₀ hK, Real.exp_neg]
    have he : 0 < Real.exp C := Real.exp_pos C
    rw [← div_eq_inv_mul, le_div_iff₀ he]
    exact hK0
  have h4 : Real.log ((l + L) / K) ≤ -C := by
    have := Real.log_le_log (div_pos hlL hK) h3
    rwa [Real.log_exp] at this
  have h5 : l * Real.log ((l + L) / K) ≤ l * (-C) := mul_le_mul_of_nonneg_left h4 hl.le
  have h6 : l * (-C) = -((k + l) * Real.log 2 + M) := by
    rw [hC]
    field_simp
  linarith

end IlmTheory.FirstMet
