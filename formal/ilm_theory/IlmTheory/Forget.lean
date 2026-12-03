import Mathlib
import IlmTheory.Price

/-!
# What a table that forgets pays

The learner keeps its counts in tables of fixed size. A context that finds another in its place takes the
place, and the counts that stood there are lost: when the first context returns it is counted from nothing.
To the cell this is a run of answers cut into pieces with the count cleared between them, and a cell that
is cleared `m - 1` times is `m` cells (`IlmTheory.Price`). This file says what that costs.

* `cleared_within`, `cleared_within_log`: against any one rate for the whole run, a cell cleared into `m`
  pieces loses at most the product of `n_c + 1` over its pieces, at most `m log (1 + n / m)` in logarithms,
  where a cell that keeps its count loses at most `log (1 + n)`.
* `fact_counted`, `fact_cleared`, `forgetting_a_fact_is_paid_in_full`: for a fact (a context whose answer is
  always the same) that bound is met exactly: the fact is written again at every piece.
* `forgetting_a_fact_never_helps`: a fact is never cheaper for being forgotten.
* `fact_forgotten_each_time`: forgotten between every two returns, it costs one bit at every return.
* `clearing_helps_after_a_change`: a count that is cleared where the answer changes pays less than one
  that is kept. Forgetting is a cost where the text repeats itself and a gain where it has changed.
* `saving_nonneg`, `saving_mono`, `less_counted_gives_way`: what a count of `n` saves when its fact returns
  grows with `n`; if of two contexts the one counted more is also the likelier to return, the expected
  saving kept is larger when the less counted gives way. That is the rule of the two places.
-/

namespace IlmTheory.Forget

open Finset BigOperators IlmTheory.Price

section Pieces

variable {ι : Type*} [Fintype ι]

/-- The probability a cell gives a run of answers when its count is cleared between the pieces of the
run: every piece is counted from nothing. -/
noncomputable def cleared (piece : ι → List Bool) : ℝ := ∏ c, counted 0 0 (piece c)

/-- A cleared cell still gives every run a positive probability. -/
theorem cleared_pos (piece : ι → List Bool) : 0 < cleared piece :=
  Finset.prod_pos fun c _ => counted_pos (piece c)

/-- **What forgetting costs at most.** Whatever one rate is named afterwards for the whole run, the
probability it gives the run is at most the product over the pieces of `n_c + 1` times the probability
the cleared cell gave it. -/
theorem cleared_within (piece : ι → List Bool) (θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) :
    θ ^ (∑ c, (piece c).count true) * (1 - θ) ^ (∑ c, (piece c).count false)
      ≤ (∏ c, (((piece c).length : ℝ) + 1)) * cleared piece := by
  have h := table_within_price piece (fun _ => θ) (fun _ => h0) (fun _ => h1)
  rw [Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum, Finset.prod_pow_eq_pow_sum] at h
  exact h

/-- In logarithms: a cell cleared into `m` pieces over `n` answers loses at most `m log (1 + n / m)` to
any one rate. With `m = 1` this is the price of a count, `log (1 + n)`. -/
theorem cleared_within_log [Nonempty ι] (piece : ι → List Bool) (θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1)
    (hpos : 0 < θ ^ (∑ c, (piece c).count true) * (1 - θ) ^ (∑ c, (piece c).count false)) :
    -Real.log (cleared piece)
      ≤ -Real.log (θ ^ (∑ c, (piece c).count true) * (1 - θ) ^ (∑ c, (piece c).count false))
        + (Fintype.card ι : ℝ)
            * Real.log (1 + (∑ c, ((piece c).length : ℝ)) / (Fintype.card ι : ℝ)) := by
  have h := cleared_within piece θ h0 h1
  have hc := cleared_pos piece
  have hP : (0 : ℝ) < ∏ c, (((piece c).length : ℝ) + 1) :=
    Finset.prod_pos fun c _ => by positivity
  have h2 := Real.log_le_log hpos h
  rw [Real.log_mul hP.ne' hc.ne', Real.log_prod _ _ (fun c _ => by positivity)] at h2
  have h3 := price_le_of_cells (fun c => ((piece c).length : ℝ)) (fun c => by positivity)
  linarith

/-- A fact met `n` times in a cell that keeps its count: probability `1 / (n + 1)` in all. -/
theorem fact_counted (n : ℕ) : counted 0 0 (List.replicate n true) = 1 / ((n : ℝ) + 1) := by
  have hk : (List.replicate n true).count true = n := by simp
  have hm : (List.replicate n true).count false = 0 :=
    List.count_eq_zero_of_not_mem (by simp [List.mem_replicate])
  rw [counted_eq, hk, hm, List.length_replicate, Nat.factorial_succ]
  push_cast
  have : (0 : ℝ) < (n.factorial : ℝ) := by positivity
  field_simp
  ring

/-- The same for a fact whose answer is no. -/
theorem fact_counted_no (n : ℕ) : counted 0 0 (List.replicate n false) = 1 / ((n : ℝ) + 1) := by
  have hk : (List.replicate n false).count true = 0 :=
    List.count_eq_zero_of_not_mem (by simp [List.mem_replicate])
  have hm : (List.replicate n false).count false = n := by simp
  rw [counted_eq, hk, hm, List.length_replicate, Nat.factorial_succ]
  push_cast
  have : (0 : ℝ) < (n.factorial : ℝ) := by positivity
  field_simp
  ring

/-- A fact in a cell cleared between pieces of `n_c` returns: one over the product of `n_c + 1`. -/
theorem fact_cleared (n : ι → ℕ) :
    cleared (fun c => List.replicate (n c) true) = 1 / ∏ c, ((n c : ℝ) + 1) := by
  unfold cleared
  simp_rw [fact_counted]
  rw [Finset.prod_div_distrib, Finset.prod_const_one]

/-- **A forgotten fact is paid for in full.** The rate one gives a fact probability one, and the cleared
cell gives it exactly one over the product of `n_c + 1`: the bound of `cleared_within` is met. -/
theorem forgetting_a_fact_is_paid_in_full (n : ι → ℕ) :
    (∏ c, ((n c : ℝ) + 1)) * cleared (fun c => List.replicate (n c) true) = 1 := by
  rw [fact_cleared]
  have : (0 : ℝ) < ∏ c, ((n c : ℝ) + 1) := Finset.prod_pos fun c _ => by positivity
  field_simp

/-- **Forgetting a fact never helps.** The cleared cell gives a fact at most the probability that a cell
which kept its count gives it. -/
theorem forgetting_a_fact_never_helps (n : ι → ℕ) :
    cleared (fun c => List.replicate (n c) true)
      ≤ counted 0 0 (List.replicate (∑ c, n c) true) := by
  rw [fact_cleared, fact_counted]
  have h := one_add_sum_le_prod Finset.univ (fun c => (n c : ℝ)) (fun c => by positivity)
  have e : ∏ c, ((n c : ℝ) + 1) = ∏ c, (1 + (n c : ℝ)) :=
    Finset.prod_congr rfl fun c _ => add_comm _ _
  have hpos : (0 : ℝ) < (((∑ c, n c : ℕ) : ℝ) + 1) := by positivity
  apply one_div_le_one_div_of_le hpos
  push_cast
  rw [e]
  linarith

/-- Forgotten between every two returns, a fact costs one bit at every return: it has taught the cell
nothing. -/
theorem fact_forgotten_each_time : cleared (fun _ : ι => [true]) = (1 / 2 : ℝ) ^ Fintype.card ι :=
  all_new_costs_a_bit_each (fun _ : ι => [true]) (fun _ => rfl)

end Pieces

/-! ### Where forgetting pays -/

/-- `(a + 1)! (b + 1)! ≤ (a + b + 1)!`. -/
theorem factorial_succ_mul_le (a b : ℕ) :
    (a + 1).factorial * (b + 1).factorial ≤ (a + b + 1).factorial := by
  induction b with
  | zero => simp
  | succ b ih =>
    have e1 : (b + 1 + 1).factorial = (b + 2) * (b + 1).factorial := Nat.factorial_succ (b + 1)
    have e2 : (a + (b + 1) + 1).factorial = (a + b + 2) * (a + b + 1).factorial := by
      have : a + (b + 1) + 1 = (a + b + 1) + 1 := by omega
      rw [this, Nat.factorial_succ]
    rw [e1, e2]
    calc (a + 1).factorial * ((b + 2) * (b + 1).factorial)
        = (b + 2) * ((a + 1).factorial * (b + 1).factorial) := by ring
      _ ≤ (b + 2) * (a + b + 1).factorial := Nat.mul_le_mul_left _ ih
      _ ≤ (a + b + 2) * (a + b + 1).factorial := Nat.mul_le_mul_right _ (by omega)

/-- **Clearing helps after a change.** A context that answered yes `a` times and then no `b` times is
given at least as much probability by a cell cleared at the change as by a cell that kept its count. -/
theorem clearing_helps_after_a_change (a b : ℕ) :
    counted 0 0 (List.replicate a true ++ List.replicate b false)
      ≤ counted 0 0 (List.replicate a true) * counted 0 0 (List.replicate b false) := by
  have z1 : (List.replicate b false).count true = 0 :=
    List.count_eq_zero_of_not_mem (by simp [List.mem_replicate])
  have z2 : (List.replicate a true).count false = 0 :=
    List.count_eq_zero_of_not_mem (by simp [List.mem_replicate])
  have hk : (List.replicate a true ++ List.replicate b false).count true = a := by
    rw [List.count_append, z1]; simp
  have hm : (List.replicate a true ++ List.replicate b false).count false = b := by
    rw [List.count_append, z2]; simp
  have hl : (List.replicate a true ++ List.replicate b false).length = a + b := by simp
  rw [counted_eq, hk, hm, hl, fact_counted, fact_counted_no]
  have h := factorial_succ_mul_le a b
  have hR : (((a + 1).factorial * (b + 1).factorial : ℕ) : ℝ) ≤ ((a + b + 1).factorial : ℝ) := by
    exact_mod_cast h
  rw [Nat.factorial_succ a, Nat.factorial_succ b] at hR
  push_cast at hR
  have hF : (0 : ℝ) < ((a + b + 1).factorial : ℝ) := by positivity
  rw [div_mul_div_comm, div_le_div_iff hF (by positivity)]
  nlinarith [hR]

/-! ### Which of two contexts gives way -/

/-- What a count of `n` saves when its fact returns: the answer costs `log ((n + 2) / (n + 1))` where
from nothing it costs `log 2`. -/
noncomputable def saving (n : ℕ) : ℝ := Real.log (2 * ((n : ℝ) + 1) / ((n : ℝ) + 2))

/-- A count never makes the return of its fact dearer. -/
theorem saving_nonneg (n : ℕ) : 0 ≤ saving n := by
  unfold saving
  apply Real.log_nonneg
  rw [le_div_iff₀ (by positivity)]
  have : (0 : ℝ) ≤ (n : ℝ) := by positivity
  linarith

/-- The more a context has counted, the more its count saves at the next return. -/
theorem saving_mono {a b : ℕ} (h : b ≤ a) : saving b ≤ saving a := by
  unfold saving
  have hab : (b : ℝ) ≤ (a : ℝ) := by exact_mod_cast h
  apply Real.log_le_log (by positivity)
  rw [div_le_div_iff (by positivity) (by positivity)]
  nlinarith

/-- **The less counted gives way.** If each of two contexts returns with a chance in proportion to its
count, the expected saving that is lost with the less counted context is at most what would be lost with
the other. -/
theorem less_counted_gives_way {a b : ℕ} (h : b ≤ a) :
    (b : ℝ) * saving b ≤ (a : ℝ) * saving a := by
  have hab : (b : ℝ) ≤ (a : ℝ) := by exact_mod_cast h
  have h1 := saving_mono h
  have h2 := saving_nonneg b
  nlinarith

end IlmTheory.Forget
