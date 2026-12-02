import Mathlib

namespace PairedReasonSensitivity
open scoped BigOperators

/-- Two pictured pages license disjoint complete replies. Even if each reply can
be phrased in many ways, the mean probability assigned to correct meanings
is bounded by one half plus half the total variation of the stopped writers.
Include timeouts among the possible outputs to retain normalization. -/
theorem paired_accuracy_bound {ι : Type*} [Fintype ι] (p q : ι → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1)
    (nonneg : ∀ i, 0 ≤ q i) (A B : Finset ι) (distinct : Disjoint A B) :
    ((∑ i ∈ A, p i) + ∑ i ∈ B, q i) / 2 ≤
      (1 + (∑ i, |p i - q i|) / 2) / 2 := by
  classical
  have cover : (∑ i ∈ A, q i) + ∑ i ∈ B, q i ≤ 1 := by
    rw [← Finset.sum_union distinct, ← hq]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (by aesop)
  let pos := fun i => (|p i - q i| + (p i - q i)) / 2
  have hpos (i) : 0 ≤ pos i := by
    dsimp [pos]
    linarith [neg_abs_le (p i - q i)]
  have diff : ∑ i ∈ A, (p i - q i) ≤ ∑ i, pos i := by
    calc
      ∑ i ∈ A, (p i - q i) ≤ ∑ i ∈ A, pos i := by
        apply Finset.sum_le_sum
        intro i _
        dsimp [pos]
        linarith [le_abs_self (p i - q i)]
      _ ≤ ∑ i, pos i := Finset.sum_le_sum_of_subset_of_nonneg
        (Finset.subset_univ _) (by aesop)
  have total : (∑ i, pos i) = (∑ i, |p i - q i|) / 2 := by
    simp [pos, ← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_sub_distrib, hp, hq]
  rw [total, Finset.sum_sub_distrib] at diff
  linarith

#print axioms paired_accuracy_bound
end PairedReasonSensitivity
