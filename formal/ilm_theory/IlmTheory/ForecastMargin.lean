import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# The part of a forecast that cannot come from copying its anchor

Fix a visible page. Take two possible endings of the same width, and let
x be the initial teacher state. A direction even as naive as -x can have
large cosine with y-x. Compare endings y and z after removing the direction
parallel to x. Normalization is total, assigning the zero vector to zero.
-/

namespace IlmTheory.ForecastMargin
open scoped RealInnerProductSpace
variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

noncomputable def unit (v : V) : V := ‖v‖⁻¹ • v
noncomputable def residual (a u : V) : V := u - ⟪u, a⟫ • a
noncomputable def preference (a u b : V) : ℝ := ⟪residual a u, b⟫
noncomputable def score (x p y z : V) : ℝ :=
  preference (unit x) (unit p) (unit (y-z))

theorem recession_identity (x y : V) :
    2 * ⟪-x, y - x⟫ = ‖y - x‖ ^ 2 + ‖x‖ ^ 2 - ‖y‖ ^ 2 := by
  rw [norm_sub_sq_real, inner_neg_left, inner_sub_right, real_inner_self_eq_norm_sq,
    real_inner_comm x y]
  ring

theorem equal_length_cosine (x y : V) (he : ‖x‖ = ‖y‖) (hx : ‖x‖ ≠ 0)
    (hd : ‖y - x‖ ≠ 0) :
    ⟪-x, y-x⟫ / (‖x‖ * ‖y-x‖) = ‖y-x‖ / (2 * ‖x‖) := by
  have h : 2 * ⟪-x, y - x⟫ = ‖y-x‖^2 := by
    rw [recession_identity, he]
    ring
  field_simp
  rw [inner_neg_left] at h
  nlinarith [congrArg (fun r => r * ‖x‖) h]

theorem unit_zero : unit (0 : V) = 0 := by simp [unit]

theorem unit_neg (x : V) : unit (-x) = -unit x := by
  simp [unit]

theorem norm_unit (x : V) (hx : x ≠ 0) : ‖unit x‖ = 1 := by
  unfold unit
  rw [norm_smul, Real.norm_eq_abs, abs_inv, abs_norm, inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx)]

theorem preference_split (a u b : V) :
    preference a u b = ⟪u, b⟫ - ⟪u, a⟫ * ⟪a, b⟫ := by
  simp only [preference, residual, inner_sub_left, real_inner_smul_left]

theorem residual_orthogonal (a u : V) (h : ‖a‖ = 1) :
    ⟪residual a u, a⟫ = 0 := by
  simp [residual, inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq, h]

theorem residual_add_anchor (a u : V) (c : ℝ) (h : ‖a‖ = 1) :
    residual a (u + c • a) = residual a u := by
  simp only [residual, inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq,
    h, one_pow, mul_one, add_smul]
  abel

theorem parallel_zero (a b : V) (c : ℝ) (h : ‖a‖ = 1) :
    preference a (c • a) b = 0 := by
  simp [preference_split, real_inner_smul_left, real_inner_self_eq_norm_sq, h]

theorem anchor_alone (x y z : V) : score x (-x) y z = 0 := by
  by_cases hx : x = 0
  · simp [hx, score, unit_zero, preference_split]
  · rw [score, unit_neg, ← neg_one_smul ℝ (unit x)]
    exact parallel_zero _ _ _ (norm_unit x hx)

theorem score_reverse (x p y z : V) :
    score x p z y = -score x p y z := by
  simp only [score, preference, ← neg_sub y z, unit_neg, inner_neg_right]

theorem same_endings (x p y : V) : score x p y y = 0 := by
  simp [score, preference, unit_zero]

theorem residual_size (a u : V) (ha : ‖a‖ = 1) :
    ‖residual a u‖ ^ 2 = ‖u‖ ^ 2 - ⟪u,a⟫ ^ 2 := by
  rw [residual, norm_sub_sq_real, ← real_inner_self_eq_norm_sq (⟪u,a⟫ • a),
    real_inner_smul_right, real_inner_smul_left, real_inner_smul_right,
    real_inner_self_eq_norm_sq, ha]
  ring

theorem squared_bound (a u b : V) (ha : ‖a‖ = 1) (hu : ‖u‖ = 1) (hb : ‖b‖ = 1) :
    preference a u b ^ 2 ≤ 1 - ⟪u, a⟫ ^ 2 := by
  have h : |preference a u b| ≤ ‖residual a u‖ := by
    simpa [preference, hb] using abs_real_inner_le_norm (residual a u) b
  have k := mul_self_le_mul_self (abs_nonneg _) h
  rw [← pow_two, ← pow_two] at k
  simpa [sq_abs, residual_size _ _ ha, hu] using k

theorem assignment_energy (r y z : V) (he : ‖y‖ = ‖z‖) :
    ‖r-z‖^2 - ‖r-y‖^2 = 2 * ⟪r, y-z⟫ := by
  rw [norm_sub_sq_real, norm_sub_sq_real, inner_sub_right, he]
  ring

theorem swap_mean_zero {ι : Type*} [Fintype ι] (π : Equiv.Perm ι)
    (f : ι → ℝ) (swap : ∀ i, f (π i) = - f i) : ∑ i, f i = 0 := by
  have h := Equiv.sum_comp π f
  simp_rw [swap] at h
  rw [Finset.sum_neg_distrib] at h
  linarith

end IlmTheory.ForecastMargin
