import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Can a prediction of visual features change which answer wins?

Fix the observed question and page. The contextual score for an interval
already includes the start and end, interaction, and length prior. Only
the two predicted directions vary. A and B are the two differences
between candidate and rival visual keys. They need not be normalized.
-/

namespace IlmTheory.AnswerDirection
open scoped RealInnerProductSpace
open Finset

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def lead (m : ℝ) (a b p q : E) : ℝ :=
  m + 4 * (⟪p, a⟫ + ⟪q, b⟫)

noncomputable def point (a : E) : E := ‖a‖⁻¹ • a

theorem point_feasible (a : E) : ‖point a‖ ≤ 1 := by
  by_cases ha : a = 0
  · simp [ha, point]
  · rw [point, norm_smul, Real.norm_eq_abs, abs_inv, abs_norm,
        inv_mul_cancel₀ (norm_ne_zero_iff.mpr ha)]

theorem point_attains (a : E) : ⟪point a, a⟫ = ‖a‖ := by
  by_cases ha : a = 0
  · simp [ha]
  · rw [point, real_inner_smul_left, real_inner_self_eq_norm_sq, pow_two, ← mul_assoc,
        inv_mul_cancel₀ (norm_ne_zero_iff.mpr ha), one_mul]

theorem upper (m : ℝ) (a b p q : E) (hp : ‖p‖ ≤ 1) (hq : ‖q‖ ≤ 1) :
    lead m a b p q ≤ m + 4 * (‖a‖ + ‖b‖) := by
  have u := (real_inner_le_norm p a).trans (mul_le_mul_of_nonneg_right hp (norm_nonneg a))
  have v := (real_inner_le_norm q b).trans (mul_le_mul_of_nonneg_right hq (norm_nonneg b))
  unfold lead
  linarith

theorem tight (m : ℝ) (a b : E) :
    lead m a b (point a) (point b) = m + 4 * (‖a‖ + ‖b‖) := by
  rw [lead, point_attains, point_attains]

theorem stable_iff (m : ℝ) (a b : E) :
    (∀ p q : E, ‖p‖ ≤ 1 → ‖q‖ ≤ 1 → 0 < lead m a b p q) ↔
    4 * (‖a‖ + ‖b‖) < m := by
  constructor
  · intro h
    have H := h (-(point a)) (-(point b)) (by rw [norm_neg]; exact point_feasible a)
      (by rw [norm_neg]; exact point_feasible b)
    rw [lead, inner_neg_left, inner_neg_left, point_attains, point_attains] at H
    linarith
  · intro h p q hp hq
    have H := upper m a b (-p) (-q) (by rwa [norm_neg]) (by rwa [norm_neg])
    rw [lead, inner_neg_left, inner_neg_left] at H
    unfold lead
    linarith

/-- Simultaneous robustness against any family of rival intervals. -/
theorem stable_winner {I : Type*} (m : I → ℝ) (a b : I → E) :
    (∀ p q : E, ‖p‖ ≤ 1 → ‖q‖ ≤ 1 → ∀ i, 0 < lead (m i) (a i) (b i) p q) ↔
    ∀ i, 4 * (‖a i‖ + ‖b i‖) < m i := by
  constructor
  · intro h i
    exact (stable_iff _ _ _).mp (fun p q hp hq => h p q hp hq i)
  · intro h p q hp hq i
    exact (stable_iff _ _ _).mpr (h i) p q hp hq

/-- Perfect target keys give a squared-distance margin for unit key pairs. -/
theorem perfect (m : ℝ) (x y u v : E)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    lead m (x-u) (y-v) x y = m + 2 * (‖x-u‖^2 + ‖y-v‖^2) := by
  rw [lead, inner_sub_right, inner_sub_right, real_inner_self_eq_norm_sq,
      real_inner_self_eq_norm_sq, norm_sub_sq_real, norm_sub_sq_real, hx, hy, hu, hv]
  ring

/-- A certificate using the actual prediction errors, with no unit norm assumption. -/
theorem error_budget (m : ℝ) (a b x y p q : E) :
    lead m a b x y - 4 * (‖x-p‖ * ‖a‖ + ‖y-q‖ * ‖b‖) ≤ lead m a b p q := by
  have hp := real_inner_le_norm (x-p) a
  have hq := real_inner_le_norm (y-q) b
  rw [inner_sub_left] at hp hq
  unfold lead
  linarith

/-- Even where no single rival can exclude a candidate, a mixture can.
Weights need not sum to one. All nonnegative scalings give the same test. -/
theorem excluded_by_mixture {I : Type*} (s : Finset I)
    (w m : I → ℝ) (a b : I → E) (hw : ∀ i ∈ s, 0 ≤ w i)
    (hc : (∑ i ∈ s, w i * m i) + 4 *
      (‖∑ i ∈ s, w i • a i‖ + ‖∑ i ∈ s, w i • b i‖) < 0)
    (p q : E) (hp : ‖p‖ ≤ 1) (hq : ‖q‖ ≤ 1) :
    ∃ i ∈ s, lead (m i) (a i) (b i) p q < 0 := by
  by_contra h
  have good : ∀ i ∈ s, 0 ≤ w i * lead (m i) (a i) (b i) p q := by
    intro i hi
    exact mul_nonneg (hw i hi) (le_of_not_gt (fun hlt => h ⟨i, hi, hlt⟩))
  have bad := lt_of_le_of_lt (upper _ _ _ p q hp hq) hc
  have eq : lead (∑ i ∈ s, w i * m i) (∑ i ∈ s, w i • a i) (∑ i ∈ s, w i • b i) p q =
      ∑ i ∈ s, w i * lead (m i) (a i) (b i) p q := by
    simp only [lead, inner_sum, real_inner_smul_right, ← sum_add_distrib, mul_sum]
    apply sum_congr rfl
    intro i _
    ring
  rw [eq] at bad
  exact (not_lt_of_ge (sum_nonneg good)) bad

end IlmTheory.AnswerDirection
