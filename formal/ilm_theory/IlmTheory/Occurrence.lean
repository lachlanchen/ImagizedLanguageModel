import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Group.Units.Equiv
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-! # A within-glyph control for predictive training

Index the occurrences of one fixed glyph by a nonempty finite cyclic group.
The calculation holds for any finite additive group. A site has weight zero
when it is outside the batch. Visible and hidden sites can have different
normalizations. Hold the student and the weights fixed while taking the
mean. No assumption on independence of the occurrences is used. -/

namespace IlmTheory.Occurrence

open scoped BigOperators
variable {I D : Type*} [Fintype I] [AddGroup I] [Fintype D]

/-- Every realized shift preserves all target counts, including multiplicities. -/
theorem preserve (f : I → ℝ) (d : I) :
    ∑ i, f (i + d) = ∑ i, f i :=
  Equiv.sum_comp (Equiv.addRight d) f

/-- For one site, the list of possible donors covers the group once. -/
theorem donors (i : I) (f : I → ℝ) :
    ∑ d, f (i + d) = ∑ j, f j :=
  Equiv.sum_comp (Equiv.addLeft i) f

noncomputable def mean (f : I → ℝ) : ℝ :=
  (Fintype.card I : ℝ)⁻¹ * ∑ i, f i

omit [AddGroup I] in
theorem mean_constant [Nonempty I] (a : ℝ) : mean (fun _ : I => a) = a := by
  have hn : (Fintype.card I : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp only [mean, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  exact inv_mul_cancel_left₀ hn a

/-- The expected count of surviving addresses is one, even for a singleton.
All sites of the same glyph rotate together. -/
theorem fixed [DecidableEq I] :
    mean (fun d : I => ∑ i : I, if i + d = i then (1 : ℝ) else 0) = 1 := by
  unfold mean
  rw [Finset.sum_comm]
  have h (i : I) : (∑ d, if i + d = i then (1 : ℝ) else 0) = 1 := by
    simp
  simp only [h]
  exact mean_constant (I := I) 1

noncomputable def centered (f : I → ℝ) (i : I) := f i - mean f

omit [AddGroup I] in
theorem centered_sum [Nonempty I] (f : I → ℝ) : ∑ i, centered f i = 0 := by
  have hn : (Fintype.card I : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp only [centered, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul, mean, mul_inv_cancel_left₀ hn, sub_self]

/-- One feature, with any site weights absorbed in the student. -/
theorem single (x y : I → ℝ) :
    (∑ i, x i * y i) - mean (fun d : I => ∑ i, x i * y (i+d)) =
    ∑ i, centered x i * centered y i := by
  have h : mean (fun d : I => ∑ i, x i * y (i+d)) = ∑ i, x i * mean y := by
    unfold mean
    rw [Finset.sum_comm, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Finset.mul_sum, donors]
    ring
  rw [h, ← Finset.sum_sub_distrib]
  conv_lhs =>
    enter [2,i]
    rw [← mul_sub]
  change (∑ i, x i * centered y i) = _
  calc
    _ = (∑ i, x i * centered y i) - mean x * (∑ i, centered y i) := by
      rw [centered_sum, mul_zero, sub_zero]
    _ = _ := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      rw [← sub_mul]
      rfl

/-- Weighted cosine loss for unit features. The algebra holds without unit norms. -/
noncomputable def loss (w : I → ℝ) (s t : I → D → ℝ) (d : I) : ℝ :=
  ∑ i, w i * (1 - ∑ k, s i k * t (i+d) k)

theorem loss_form (w : I → ℝ) (s t : I → D → ℝ) (d : I) :
    loss w s t d = (∑ i, w i) - ∑ k, ∑ i, (w i * s i k) * t (i+d) k := by
  unfold loss
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun k i => w i * s i k * t (i+d) k)]
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [mul_sub, mul_one, Finset.mul_sum, mul_assoc]

/-- The mean loss difference measures within-glyph covariance with the
weighted student. Any per-coordinate constant can be removed from the
student contribution without a balance assumption on the site weights. -/
theorem alignment (w : I → ℝ) (s t : I → D → ℝ) :
    mean (loss w s t) - loss w s t 0 =
      ∑ k, ∑ i, centered (fun j => w j * s j k) i * centered (fun j => t j k) i := by
  have decl (x : I → ℝ) (a : ℝ) :
      mean (fun i => a - x i) = a - mean x := by
    unfold mean
    rw [Finset.sum_sub_distrib, mul_sub]
    rw [show (Fintype.card I : ℝ)⁻¹ * (∑ _i : I, a) = a from mean_constant (I := I) a]
  have exchange (f : D → I → ℝ) :
      mean (fun i : I => ∑ k, f k i) = ∑ k, mean (f k) := by
    unfold mean
    rw [Finset.sum_comm, Finset.mul_sum]
  rw [show loss w s t = fun d => (∑ i, w i) - ∑ k, ∑ i, w i * s i k * t (i+d) k
    from funext (loss_form w s t)]
  have cancel (a b c : ℝ) : a-b-(a-c) = c-b := by ring
  rw [decl, cancel, exchange (fun k d => ∑ i, w i * s i k * t (i+d) k)]
  simp only [add_zero]
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k _
  exact single (fun i => w i * s i k) (fun i => t i k)

/-- Predicting only the identity prototype cannot systematically improve
matched alignment over a within-glyph rotation. -/
theorem prototype (w : I → ℝ) (s : I → D → ℝ) (u : D → ℝ) :
    mean (loss w s (fun _ => u)) = loss w s (fun _ => u) 0 := by
  apply sub_eq_zero.mp
  rw [alignment]
  simp [centered, mean_constant]

end IlmTheory.Occurrence
