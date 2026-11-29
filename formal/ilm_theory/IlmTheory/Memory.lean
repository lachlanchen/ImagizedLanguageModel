import IlmTheory.Dynamics

/-!
# Pruning the count memory exactly (E6)

One context of an interpolated Kneser–Ney table assigns
`p(y) = (k y + β · l y) / N`. Here `k y = max(c y − d, 0)` is the discounted
count, `β = d · T` is the back-off mass, `l` is the lower-order distribution,
and `N` is the context's total, so that `∑ k + β = N`.

A count cutoff deletes the pairs in a set `P`. Each of them is seen once, so
its discounted count is `1 − d`. If their discount mass is given to the
back-off, `β' = β + (1 − d) · |P|`, then:

* `kn_normalised`, `cutoff_normalised` : the pruned context is still an exact
  distribution;
* `cutoff_tv` : it moves at most `2 (1 − d) |P| / N` of total variation.

Contexts whose pairs are all pruned have `β' = N`, so they back off with
weight one and can be deleted outright.
-/

open Finset

set_option linter.unusedSectionVars false

namespace IlmTheory

variable {Y : Type*} [Fintype Y] [DecidableEq Y]

/-- One Kneser–Ney context is normalised whenever its masses add up to its total. -/
theorem kn_normalised (k l : Y → ℝ) (β N : ℝ) (hN : N ≠ 0) (hl : ∑ y, l y = 1)
    (hk : ∑ y, k y + β = N) : ∑ y, (k y + β * l y) / N = 1 := by
  rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, hl, mul_one, hk, div_self hN]

/-- The pruned discounted counts. -/
def pruneK (k : Y → ℝ) (P : Finset Y) (y : Y) : ℝ := if y ∈ P then 0 else k y

lemma sum_pruneK (k : Y → ℝ) (P : Finset Y) (d : ℝ) (hP : ∀ y ∈ P, k y = 1 - d) :
    ∑ y, pruneK k P y = ∑ y, k y - (1 - d) * P.card := by
  have h : ∀ y, pruneK k P y = k y - (if y ∈ P then 1 - d else 0) := by
    intro y
    unfold pruneK
    by_cases hy : y ∈ P
    · simp [hy, hP y hy]
    · simp [hy]
  simp only [h, Finset.sum_sub_distrib]
  rw [← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul]
  ring

/-- **A count cutoff with renormalised back-off stays an exact distribution.** -/
theorem cutoff_normalised (k l : Y → ℝ) (P : Finset Y) (d β N : ℝ) (hN : N ≠ 0)
    (hl : ∑ y, l y = 1) (hk : ∑ y, k y + β = N) (hP : ∀ y ∈ P, k y = 1 - d) :
    ∑ y, (pruneK k P y + (β + (1 - d) * P.card) * l y) / N = 1 := by
  apply kn_normalised _ _ _ _ hN hl
  rw [sum_pruneK k P d hP]
  linarith

/-- **Pruning moves at most `2 (1 − d) |P| / N` of total variation.** -/
theorem cutoff_tv (k l : Y → ℝ) (P : Finset Y) (d β N : ℝ) (hd : d ≤ 1) (hN : 0 < N)
    (hl0 : ∀ y, 0 ≤ l y) (hl : ∑ y, l y = 1) (hP : ∀ y ∈ P, k y = 1 - d) :
    ∑ y, |(pruneK k P y + (β + (1 - d) * P.card) * l y) / N - (k y + β * l y) / N|
      ≤ 2 * (1 - d) * P.card / N := by
  have hterm : ∀ y, |(pruneK k P y + (β + (1 - d) * P.card) * l y) / N - (k y + β * l y) / N|
      ≤ ((if y ∈ P then 1 - d else 0) + (1 - d) * P.card * l y) / N := by
    intro y
    have h1d : 0 ≤ 1 - d := by linarith
    have eq : (pruneK k P y + (β + (1 - d) * P.card) * l y) / N - (k y + β * l y) / N =
        (-(if y ∈ P then 1 - d else 0) + (1 - d) * P.card * l y) / N := by
      unfold pruneK
      by_cases hy : y ∈ P
      · simp only [hy, if_true, hP y hy]; ring
      · simp only [hy, if_false]; ring
    rw [eq, abs_div, abs_of_pos hN]
    apply div_le_div_of_nonneg_right _ hN.le
    have hc : 0 ≤ (1 - d) * (P.card : ℝ) * l y := mul_nonneg (mul_nonneg h1d (Nat.cast_nonneg _)) (hl0 y)
    have hi : 0 ≤ (if y ∈ P then 1 - d else 0) := by split_ifs <;> linarith
    calc |-(if y ∈ P then 1 - d else 0) + (1 - d) * P.card * l y|
        ≤ |-(if y ∈ P then 1 - d else 0)| + |(1 - d) * P.card * l y| := abs_add _ _
      _ = (if y ∈ P then 1 - d else 0) + (1 - d) * P.card * l y := by
          rw [abs_neg, abs_of_nonneg hi, abs_of_nonneg hc]
  calc ∑ y, |(pruneK k P y + (β + (1 - d) * P.card) * l y) / N - (k y + β * l y) / N|
      ≤ ∑ y, ((if y ∈ P then 1 - d else 0) + (1 - d) * P.card * l y) / N :=
        Finset.sum_le_sum fun y _ => hterm y
    _ = ((1 - d) * P.card + (1 - d) * P.card * 1) / N := by
        rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, hl,
          ← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.univ_inter, Finset.sum_const,
          nsmul_eq_mul]
        ring
    _ = 2 * (1 - d) * P.card / N := by ring

end IlmTheory
