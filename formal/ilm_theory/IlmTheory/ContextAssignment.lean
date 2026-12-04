import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-! Assignment costs for physical candidate strips. -/
namespace IlmTheory.ContextAssignment
open scoped BigOperators

/-- Every bijection uses every target once, including targets of unequal length. -/
theorem target_offset {I : Type*} [Fintype I] (cost : I → I → ℝ) (offset : I → ℝ)
    (π : Equiv.Perm I) :
    ∑ i, (cost i (π i) + offset (π i)) = (∑ i, cost i (π i)) + ∑ j, offset j := by
  rw [Finset.sum_add_distrib, Equiv.sum_comp]

/-- Adding a uniform probability to individual tile masses need not add a
target-only offset to log scores. These two assignments have equal empirical
products and different products after the same additive smoothing. -/
theorem uniform_breaks_product_tie (a u : ℝ) :
    (a/2+u)*(a/8+u) - (a/4+u)*(a/4+u) = a*u/8 := by ring

/-- The scalar tile tail preserves all physical mode ties of a bucket. -/
theorem physical_order (a u x y : ℝ) (ha : 0 < a) :
    a*x + u ≤ a*y + u ↔ x ≤ y := by
  simpa only [add_le_add_iff_right] using (mul_le_mul_left ha : a*x ≤ a*y ↔ x ≤ y)

end IlmTheory.ContextAssignment
