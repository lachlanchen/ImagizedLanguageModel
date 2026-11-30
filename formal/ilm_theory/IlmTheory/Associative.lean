import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic

/-!
# Memory by superposition: meaning held as an image

A memory that stores each item by adding `value • key` into one field learns in
one pass with no gradient step. Three facts make it a sound basis for a learner.
It merges exactly and does not depend on the order of the data. Reading it with
a key returns the stored value up to crosstalk bounded by how far the keys are
from orthogonal, so orthogonal keys give exact lookup, which is the count memory.
And retrieval by a softmax over similarities, the operation of attention,
concentrates on the best match at a rate set by its margin and the sharpness.
-/

namespace IlmTheory

open Finset

variable {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The field that holds a list of (key, value) items: their superposition. -/
def superpose (items : List (E × ℝ)) : E := (items.map fun p => p.2 • p.1).sum

/-- Two memories merge by adding their fields. -/
theorem superpose_merge (a b : List (E × ℝ)) : superpose (a ++ b) = superpose a + superpose b := by
  unfold superpose
  rw [List.map_append, List.sum_append]

/-- The field does not depend on the order in which the items arrived. -/
theorem superpose_order_free {a b : List (E × ℝ)} (h : a.Perm b) : superpose a = superpose b := by
  unfold superpose
  exact (h.map _).sum_eq

/-- Reading the field with a unit key returns its value up to crosstalk: at most
`ε` times the total size of the other values, when every other key is within `ε`
of orthogonal to it. -/
theorem readout_crosstalk [Fintype ι] [DecidableEq ι] (k : ι → E) (v : ι → ℝ) (i : ι) {ε : ℝ}
    (hunit : (inner (k i) (k i) : ℝ) = 1) (hε : ∀ j, j ≠ i → |(inner (k i) (k j) : ℝ)| ≤ ε) :
    |(inner (k i) (∑ j, v j • k j) : ℝ) - v i| ≤ ε * ∑ j ∈ univ.erase i, |v j| := by
  rw [inner_sum]
  simp_rw [inner_smul_right]
  rw [← add_sum_erase univ _ (mem_univ i), hunit, mul_one, add_sub_cancel_left]
  calc |∑ j ∈ univ.erase i, v j * (inner (k i) (k j) : ℝ)|
      ≤ ∑ j ∈ univ.erase i, |v j * (inner (k i) (k j) : ℝ)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ univ.erase i, ε * |v j| := by
        apply sum_le_sum
        intro j hj
        rw [abs_mul, mul_comm]
        exact mul_le_mul_of_nonneg_right (hε j (ne_of_mem_erase hj)) (abs_nonneg _)
    _ = ε * ∑ j ∈ univ.erase i, |v j| := by rw [mul_sum]

/-- Orthogonal keys give exact lookup: the superposition memory is then a table. -/
theorem readout_exact [Fintype ι] [DecidableEq ι] (k : ι → E) (v : ι → ℝ) (i : ι)
    (hunit : (inner (k i) (k i) : ℝ) = 1) (horth : ∀ j, j ≠ i → (inner (k i) (k j) : ℝ) = 0) :
    (inner (k i) (∑ j, v j • k j) : ℝ) = v i := by
  have h := readout_crosstalk k v i hunit (ε := 0) (fun j hj => by rw [horth j hj, abs_zero])
  rw [zero_mul] at h
  exact sub_eq_zero.mp (abs_nonpos_iff.mp h)

/-- Retrieval by softmax concentrates on the best match: if every other stored
item is less similar by at least `Δ`, the total weight is at most the best
match's weight times `1 + (N - 1) e^{-βΔ}`. -/
theorem softmax_margin [Fintype ι] [DecidableEq ι] (s : ι → ℝ) (k : ι) {β Δ : ℝ} (hβ : 0 ≤ β)
    (h : ∀ j, j ≠ k → s j ≤ s k - Δ) :
    ∑ j, Real.exp (β * s j) ≤ Real.exp (β * s k) * (1 + (Fintype.card ι - 1) * Real.exp (-(β * Δ))) := by
  rw [← add_sum_erase univ _ (mem_univ k)]
  have hle : ∀ j ∈ univ.erase k, Real.exp (β * s j) ≤ Real.exp (β * s k) * Real.exp (-(β * Δ)) := by
    intro j hj
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have h2 := mul_le_mul_of_nonneg_left (h j (ne_of_mem_erase hj)) hβ
    linarith
  have hsum := sum_le_sum hle
  rw [sum_const, card_erase_of_mem (mem_univ k), card_univ, nsmul_eq_mul] at hsum
  have hpos : 1 ≤ Fintype.card ι := Fintype.card_pos_iff.mpr ⟨k⟩
  have hc : ((Fintype.card ι - 1 : ℕ) : ℝ) = (Fintype.card ι : ℝ) - 1 := by
    rw [Nat.cast_sub hpos, Nat.cast_one]
  rw [hc] at hsum
  nlinarith [hsum]

/-- Hence the weight softmax retrieval puts on the best match is at least
`1 / (1 + (N - 1) e^{-βΔ})`, which tends to 1 as the sharpness `β` grows. -/
theorem softmax_weight_lower [Fintype ι] [DecidableEq ι] (s : ι → ℝ) (k : ι) {β Δ : ℝ} (hβ : 0 ≤ β)
    (h : ∀ j, j ≠ k → s j ≤ s k - Δ) :
    1 / (1 + (Fintype.card ι - 1) * Real.exp (-(β * Δ))) ≤ Real.exp (β * s k) / ∑ j, Real.exp (β * s j) := by
  have hpos : 1 ≤ Fintype.card ι := Fintype.card_pos_iff.mpr ⟨k⟩
  have hden : 0 < 1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have h1 : (1 : ℝ) ≤ (Fintype.card ι : ℝ) := by exact_mod_cast hpos
    have h2 := (Real.exp_pos (-(β * Δ))).le
    nlinarith
  have hsum : 0 < ∑ j, Real.exp (β * s j) :=
    sum_pos (fun j _ => Real.exp_pos _) ⟨k, mem_univ k⟩
  rw [div_le_div_iff hden hsum, one_mul]
  exact softmax_margin s k hβ h

end IlmTheory
