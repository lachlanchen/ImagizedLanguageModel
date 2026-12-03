import Mathlib
import IlmTheory.Bag

/-!
# Many signs of one kind are not as many witnesses

A registered measurement (E82) fitted a linear and a quadratic reading to the count image of a far window:
the count, kind by kind, of the signs that stood there. The quadratic reading did not pay, and a reading
that is linear in the counts *and in their logarithms* found three quarters of what a hidden layer found.
This file says why that is what a source whose signs return should give.

For the urn of `IlmTheory.Bag` (every sign read is put back with another of its kind), the score of a
kind after a past is the logarithm of its starting weight plus its count, less a term that does not
depend on the kind:

* `urn_score_is_log_of_count`: `log p(y | past) = log (α m(y) + count y) − log (α + length)`.

So the reading that is exact has one number for each kind, a logarithm of a shifted count. About that
function of the count (`a > 0` is the starting weight, `n` the count):

* `step_pos`: every further sign of a kind adds to its score, so knowing only whether a kind is present
  is not enough;
* `step_lt`: each further sign adds less than the one before;
* `step_le_inv`, `step_le_share_of_first`: the sign after `n` adds at most `1 / (a + n)`, which is at
  most the share `(a + 1) / (a + n)` of what the first sign added;
* `score_lt_linear`: a reading that gives every sign of a kind the weight of the first overstates the
  score from the second sign on, and `overstatement_grows` by more with every further sign;
* `log_count_not_linear`: no constant and weight make the score a linear reading of the count;
* `log_count_not_quadratic`: no constant and two weights make it a linear and a quadratic reading.

The last two are statements about the form of the reading and hold however it is fitted.
-/

namespace IlmTheory.Saturation

open Real

/-! ## Four facts about the logarithm at a step of one -/

theorem log_step_pos {x : ℝ} (hx : 0 < x) : 0 < Real.log (x + 1) - Real.log x := by
  have := Real.log_lt_log hx (by linarith : x < x + 1)
  linarith

theorem log_step_lt {x : ℝ} (hx : 0 < x) :
    Real.log (x + 2) - Real.log (x + 1) < Real.log (x + 1) - Real.log x := by
  have h1 : (0 : ℝ) < x + 1 := by linarith
  have h2 : (0 : ℝ) < x + 2 := by linarith
  rw [← Real.log_div h2.ne' h1.ne', ← Real.log_div h1.ne' hx.ne']
  apply Real.log_lt_log (div_pos h2 h1)
  rw [div_lt_div_iff h1 hx]
  nlinarith

theorem log_step_le_inv {x : ℝ} (hx : 0 < x) : Real.log (x + 1) - Real.log x ≤ 1 / x := by
  have h1 : (0 : ℝ) < x + 1 := by linarith
  rw [← Real.log_div h1.ne' hx.ne']
  have := Real.log_le_sub_one_of_pos (div_pos h1 hx)
  have e : (x + 1) / x - 1 = 1 / x := by field_simp
  linarith

theorem inv_le_log_step {x : ℝ} (hx : 0 < x) : 1 / (x + 1) ≤ Real.log (x + 1) - Real.log x := by
  have h1 : (0 : ℝ) < x + 1 := by linarith
  rw [← Real.log_div h1.ne' hx.ne']
  have := Real.one_sub_inv_le_log_of_pos (div_pos h1 hx)
  have e : 1 - ((x + 1) / x)⁻¹ = 1 / (x + 1) := by field_simp
  linarith

/-- The third difference of the logarithm is positive: it is not a polynomial of degree two on any
four points one apart. -/
theorem log_third_difference_pos {x : ℝ} (hx : 0 < x) :
    0 < Real.log (x + 3) - 3 * Real.log (x + 2) + 3 * Real.log (x + 1) - Real.log x := by
  have h1 : (0 : ℝ) < x + 1 := by linarith
  have h2 : (0 : ℝ) < x + 2 := by linarith
  have h3 : (0 : ℝ) < x + 3 := by linarith
  have h : x * (x + 2) ^ 3 < (x + 3) * (x + 1) ^ 3 := by nlinarith
  have hl := Real.log_lt_log (mul_pos hx (pow_pos h2 3)) h
  rw [Real.log_mul hx.ne' (pow_pos h2 3).ne', Real.log_mul h3.ne' (pow_pos h1 3).ne', Real.log_pow,
    Real.log_pow] at hl
  push_cast at hl
  linarith

/-! ## The score of a kind as a function of its count -/

/-- What `n` signs of a kind add to its score, when the kind began with weight `a`. -/
noncomputable def score (a : ℝ) (n : ℕ) : ℝ := Real.log (a + n) - Real.log a

/-- What one more sign of a kind adds, when `n` have been read. -/
noncomputable def step (a : ℝ) (n : ℕ) : ℝ := Real.log (a + n + 1) - Real.log (a + n)

theorem score_zero (a : ℝ) : score a 0 = 0 := by simp [score]

theorem score_succ (a : ℝ) (n : ℕ) : score a (n + 1) = score a n + step a n := by
  have e : a + ((n + 1 : ℕ) : ℝ) = a + n + 1 := by push_cast; ring
  unfold score step
  rw [e]
  ring

/-- Every further sign of a kind adds to its score. -/
theorem step_pos {a : ℝ} (ha : 0 < a) (n : ℕ) : 0 < step a n := by
  have h : (0 : ℝ) < a + n := by positivity
  exact log_step_pos h

/-- Each further sign adds less than the one before. -/
theorem step_lt {a : ℝ} (ha : 0 < a) (n : ℕ) : step a (n + 1) < step a n := by
  have h : (0 : ℝ) < a + n := by positivity
  have e1 : a + ((n + 1 : ℕ) : ℝ) = a + n + 1 := by push_cast; ring
  have e2 : a + ((n + 1 : ℕ) : ℝ) + 1 = a + n + 2 := by push_cast; ring
  unfold step
  rw [e2, e1]
  exact log_step_lt h

theorem step_le_first {a : ℝ} (ha : 0 < a) (n : ℕ) : step a n ≤ step a 0 := by
  induction n with
  | zero => exact le_rfl
  | succ k ih => exact (step_lt ha k).le.trans ih

theorem step_lt_first {a : ℝ} (ha : 0 < a) {n : ℕ} (hn : 1 ≤ n) : step a n < step a 0 := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  exact lt_of_lt_of_le (step_lt ha k) (step_le_first ha k)

/-- The sign after `n` adds at most `1 / (a + n)`. -/
theorem step_le_inv {a : ℝ} (ha : 0 < a) (n : ℕ) : step a n ≤ 1 / (a + n) := by
  have h : (0 : ℝ) < a + n := by positivity
  exact log_step_le_inv h

/-- The sign after `n` adds at most the share `(a + 1) / (a + n)` of what the first sign added: with a
starting weight of one, the tenth sign of a kind tells at most a fifth of what the first told. -/
theorem step_le_share_of_first {a : ℝ} (ha : 0 < a) (n : ℕ) :
    step a n ≤ (a + 1) / (a + n) * step a 0 := by
  have h : (0 : ℝ) < a + n := by positivity
  have h1 : (0 : ℝ) < a + 1 := by linarith
  have hfirst : 1 / (a + 1) ≤ step a 0 := by
    have := inv_le_log_step ha
    unfold step
    simpa using this
  have hn := step_le_inv ha n
  have hmul : (a + 1) / (a + n) * (1 / (a + 1)) ≤ (a + 1) / (a + n) * step a 0 :=
    mul_le_mul_of_nonneg_left hfirst (div_pos h1 h).le
  have e : (a + 1) / (a + n) * (1 / (a + 1)) = 1 / (a + n) := by
    field_simp
    ring
  linarith

/-- A reading that gives every sign of a kind the weight of the first never understates the score. -/
theorem score_le_linear {a : ℝ} (ha : 0 < a) (n : ℕ) : score a n ≤ n * step a 0 := by
  induction n with
  | zero => simp [score]
  | succ k ih =>
    rw [score_succ]
    have := step_le_first ha k
    push_cast
    linarith

/-- From the second sign of a kind on it overstates it. -/
theorem score_lt_linear {a : ℝ} (ha : 0 < a) {n : ℕ} (hn : 2 ≤ n) : score a n < n * step a 0 := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 + 1 := ⟨n - 2, by omega⟩
  rw [score_succ]
  have h1 := score_le_linear ha (k + 1)
  have h2 := step_lt_first ha (n := k + 1) (by omega)
  push_cast at h1 ⊢
  linarith

/-- By how much a reading with the weight of the first sign overstates the score of a kind read `n`
times. -/
noncomputable def overstatement (a : ℝ) (n : ℕ) : ℝ := n * step a 0 - score a n

theorem overstatement_one (a : ℝ) : overstatement a 1 = 0 := by
  unfold overstatement score step
  norm_num

/-- The overstatement grows with every further sign of the kind. -/
theorem overstatement_grows {a : ℝ} (ha : 0 < a) {n : ℕ} (hn : 1 ≤ n) :
    overstatement a n < overstatement a (n + 1) := by
  unfold overstatement
  rw [score_succ]
  have := step_lt_first ha hn
  push_cast
  linarith

theorem overstatement_pos {a : ℝ} (ha : 0 < a) {n : ℕ} (hn : 2 ≤ n) : 0 < overstatement a n := by
  have := score_lt_linear ha hn
  unfold overstatement
  linarith

/-! ## The form of the reading -/

/-- No constant and weight make the logarithm of a shifted count a linear reading of the count. -/
theorem log_count_not_linear {a : ℝ} (ha : 0 < a) :
    ¬ ∃ c w : ℝ, ∀ n : ℕ, Real.log (a + n) = c + w * n := by
  rintro ⟨c, w, h⟩
  have h0 := h 0
  have h1 := h 1
  have h2 := h 2
  have hs := log_step_lt ha
  norm_num at h0 h1 h2
  linarith

/-- No constant and two weights make it a linear and a quadratic reading of the count. -/
theorem log_count_not_quadratic {a : ℝ} (ha : 0 < a) :
    ¬ ∃ c w v : ℝ, ∀ n : ℕ, Real.log (a + n) = c + w * n + v * (n : ℝ) ^ 2 := by
  rintro ⟨c, w, v, h⟩
  have h0 := h 0
  have h1 := h 1
  have h2 := h 2
  have h3 := h 3
  have hs := log_third_difference_pos ha
  norm_num at h0 h1 h2 h3
  linarith

/-- One weight is enough when the reading is given the logarithm of the shifted count: the score is that
logarithm less a constant. -/
theorem score_is_linear_in_log_count (a : ℝ) :
    ∃ c w : ℝ, ∀ n : ℕ, score a n = c + w * Real.log (a + n) :=
  ⟨-Real.log a, 1, fun n => by unfold score; ring⟩

/-! ## The urn -/

section urn

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- For the urn in which every sign read is put back with another of its kind, the score of a kind after
a past is the logarithm of its starting weight plus its count, less a term that is the same for every
kind. -/
theorem urn_score_is_log_of_count (α : ℝ) (m : ι → ℝ) (hα : 0 < α) (hm : ∀ a, 0 < m a) (l : List ι)
    (y : ι) :
    Real.log (Bag.predictive (Bag.urn α m) l y)
      = Real.log (α * m y + l.count y) - Real.log (α + l.length) := by
  rw [Bag.urn_predictive α m hα hm l y]
  have h1 : (0 : ℝ) < α * m y + l.count y := by
    have := mul_pos hα (hm y)
    positivity
  have h2 : (0 : ℝ) < α + l.length := by positivity
  exact Real.log_div h1.ne' h2.ne'

/-- Two pasts of the same length: the scores of a kind differ by the difference of the logarithms of
its shifted counts, whatever else the pasts hold. -/
theorem urn_score_difference (α : ℝ) (m : ι → ℝ) (hα : 0 < α) (hm : ∀ a, 0 < m a) (l l' : List ι)
    (hlen : l.length = l'.length) (y : ι) :
    Real.log (Bag.predictive (Bag.urn α m) l y) - Real.log (Bag.predictive (Bag.urn α m) l' y)
      = Real.log (α * m y + l.count y) - Real.log (α * m y + l'.count y) := by
  rw [urn_score_is_log_of_count α m hα hm l y, urn_score_is_log_of_count α m hα hm l' y, hlen]
  ring

end urn

end IlmTheory.Saturation
