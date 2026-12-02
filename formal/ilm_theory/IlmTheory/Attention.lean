import Mathlib
import IlmTheory.Requests

/-!
# Attention: weights of a superposition chosen by the sign just read

The field of `IlmTheory.Field` superposes the vectors of earlier signs with weights fixed by their distance back.
`ilm/mixer.py` (`field_attention`) adds blocks in which the weights come from scores: the last sign's query against
each earlier sign's key, plus a learned score for each distance, through a softmax.

* `weight`, `attend`: the weights and the attended vector. The weights are positive and sum to one
  (`weight_pos`, `weight_sum`), so the attended vector is no longer than the longest vector in reach
  (`attend_norm_le`) and is a pooled state in the sense of `IlmTheory.Requests` (`attend_is_pooled`): every
  statement there about weights on places applies with these weights.
* It contains what it replaces: equal scores give the plain mean (`attend_equal_scores`), and scores that fall
  linearly with the distance give a time scale of the field cut off at the window (`attend_is_scale`).
* It can do what fixed weights cannot (`IlmTheory.Requests.uniform_tolerates_only_shorter`): a sign whose score
  leads every other by `m` gets weight at least `1 / (1 + (n - 1) e^{-m})` however many signs are in reach
  (`weight_of_lead`), and the attended vector is within `2 B (1 - weight)` of that sign's vector (`attend_near`).
* Only differences of scores matter (`weight_shift`).
-/

namespace IlmTheory.Attention

open Finset

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]

/-- The weights a softmax gives to scores. -/
noncomputable def weight (s : ι → ℝ) (a : ι) : ℝ := Real.exp (s a) / ∑ b, Real.exp (s b)

/-- The attended vector: the vectors in reach superposed with those weights. -/
noncomputable def attend (s : ι → ℝ) (v : ι → E) : E := ∑ a, weight s a • v a

theorem weight_pos [Nonempty ι] (s : ι → ℝ) (a : ι) : 0 < weight s a :=
  div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)

theorem weight_sum [Nonempty ι] (s : ι → ℝ) : ∑ a, weight s a = 1 := by
  unfold weight
  rw [← Finset.sum_div]
  exact div_self (Finset.sum_pos (fun b _ => Real.exp_pos _) Finset.univ_nonempty).ne'

/-- Only differences of scores matter. -/
theorem weight_shift (s : ι → ℝ) (c : ℝ) (a : ι) : weight (fun b => s b + c) a = weight s a := by
  unfold weight
  simp only [Real.exp_add]
  rw [← Finset.sum_mul, mul_div_mul_right _ _ (Real.exp_pos c).ne']

/-- The attended vector is a pooled state with the softmax weights. -/
theorem attend_is_pooled (s : ι → ℝ) (v : ι → E) : attend s v = Requests.pooled (weight s) id v := rfl

/-- The attended vector is no longer than the longest vector in reach. -/
theorem attend_norm_le [Nonempty ι] (s : ι → ℝ) (v : ι → E) (B : ℝ) (hB : ∀ a, ‖v a‖ ≤ B) : ‖attend s v‖ ≤ B := by
  calc ‖attend s v‖ ≤ ∑ a, ‖weight s a • v a‖ := norm_sum_le _ _
    _ ≤ ∑ a, weight s a * B := by
        apply Finset.sum_le_sum
        intro a _
        rw [norm_smul, Real.norm_of_nonneg (weight_pos s a).le]
        exact mul_le_mul_of_nonneg_left (hB a) (weight_pos s a).le
    _ = B := by rw [← Finset.sum_mul, weight_sum, one_mul]

/-- Equal scores give the plain mean of the vectors in reach. -/
theorem attend_equal_scores (c : ℝ) (v : ι → E) :
    attend (fun _ : ι => c) v = (1 / (Fintype.card ι : ℝ)) • ∑ a, v a := by
  unfold attend weight
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have h : Real.exp c / ((Fintype.card ι : ℝ) * Real.exp c) = 1 / (Fintype.card ι : ℝ) := by
    rw [div_mul_eq_div_div_swap, div_self (Real.exp_pos c).ne']
  simp_rw [h]
  rw [← Finset.smul_sum]

/-- Scores that fall linearly with the distance back give a time scale of the field, cut off at the window and
divided by its total weight. -/
theorem attend_is_scale {n : ℕ} (lam : ℝ) (hl : 0 < lam) (v : Fin n → E) :
    attend (fun a : Fin n => ((a : ℕ) : ℝ) * Real.log lam) v
      = (1 / ∑ a : Fin n, lam ^ (a : ℕ)) • ∑ a : Fin n, lam ^ (a : ℕ) • v a := by
  have h : ∀ a : Fin n, Real.exp (((a : ℕ) : ℝ) * Real.log lam) = lam ^ (a : ℕ) := by
    intro a
    rw [Real.exp_nat_mul, Real.exp_log hl]
  unfold attend weight
  simp_rw [h]
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro a _
  rw [smul_smul]
  congr 1
  ring

variable [DecidableEq ι]

/-- A sign whose score leads every other by `m` gets weight at least `1 / (1 + (n - 1) e^{-m})`. -/
theorem weight_of_lead [Nonempty ι] (s : ι → ℝ) (j : ι) (m : ℝ) (h : ∀ a, a ≠ j → s a + m ≤ s j) :
    1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-m)) ≤ weight s j := by
  have hcard : (1 : ℝ) ≤ Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hZ : ∑ b, Real.exp (s b) ≤ Real.exp (s j) * (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-m)) := by
    have h1 : ∑ b, Real.exp (s b) = Real.exp (s j) + ∑ b ∈ univ.erase j, Real.exp (s b) :=
      (Finset.add_sum_erase univ _ (mem_univ j)).symm
    have h2 : ∑ b ∈ univ.erase j, Real.exp (s b) ≤ ∑ _b ∈ univ.erase j, Real.exp (s j) * Real.exp (-m) := by
      apply Finset.sum_le_sum
      intro b hb
      rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      linarith [h b (Finset.mem_erase.mp hb).1]
    rw [Finset.sum_const, Finset.card_erase_of_mem (mem_univ j), Finset.card_univ, nsmul_eq_mul,
      Nat.cast_sub Fintype.card_pos, Nat.cast_one] at h2
    rw [h1]
    linarith
  have hD : 0 < 1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-m) := by
    have := Real.exp_pos (-m)
    nlinarith
  have hZpos : 0 < ∑ b, Real.exp (s b) := Finset.sum_pos (fun b _ => Real.exp_pos _) Finset.univ_nonempty
  unfold weight
  rw [div_le_div_iff hD hZpos]
  linarith

/-- The attended vector is within `2 B (1 - weight)` of the vector of any sign in reach. -/
theorem attend_near [Nonempty ι] (s : ι → ℝ) (v : ι → E) (B : ℝ) (hB : ∀ a, ‖v a‖ ≤ B) (j : ι) :
    ‖attend s v - v j‖ ≤ 2 * B * (1 - weight s j) := by
  have h1 : attend s v - v j = ∑ a, weight s a • (v a - v j) := by
    unfold attend
    simp_rw [smul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_smul, weight_sum, one_smul]
  rw [h1]
  calc ‖∑ a, weight s a • (v a - v j)‖ ≤ ∑ a, ‖weight s a • (v a - v j)‖ := norm_sum_le _ _
    _ ≤ ∑ a, (weight s a * (2 * B) - (if a = j then weight s a * (2 * B) else 0)) := by
        apply Finset.sum_le_sum
        intro a _
        by_cases ha : a = j
        · simp [ha]
        · rw [if_neg ha, sub_zero, norm_smul, Real.norm_of_nonneg (weight_pos s a).le]
          apply mul_le_mul_of_nonneg_left _ (weight_pos s a).le
          calc ‖v a - v j‖ ≤ ‖v a‖ + ‖v j‖ := norm_sub_le _ _
            _ ≤ B + B := add_le_add (hB a) (hB j)
            _ = 2 * B := by ring
    _ = 2 * B * (1 - weight s j) := by
        rw [Finset.sum_sub_distrib, Finset.sum_ite_eq', if_pos (mem_univ j), ← Finset.sum_mul, weight_sum]
        ring

end IlmTheory.Attention
