import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
# A budget for narrowing a multiplicative feed-forward layer

The input of the two maps is held fixed. No independence between gate,
linear branch and output direction is assumed. We compare quadratic
upper bounds expressed in the two input directions of each channel.
-/
namespace IlmTheory.FoldedProjection
open scoped RealInnerProductSpace
open Finset

variable {I E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The weights can trade between the two branches. -/
theorem product_bound (u v r p q : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q) (h : r^2 ≤ p * q) :
    r * |u| * |v| ≤ (p * u^2 + q * v^2) / 2 := by
  have h0 := mul_le_mul_of_nonneg_right h (mul_nonneg (sq_nonneg u) (sq_nonneg v))
  have h1 : (r * |u| * |v|)^2 ≤ (p * u^2 + q * v^2)^2 / 4 := by
    rw [mul_pow, mul_pow, sq_abs, sq_abs]
    nlinarith only [h0, sq_nonneg (p * u^2 - q * v^2)]
  have h2 := add_nonneg (mul_nonneg hp (sq_nonneg u)) (mul_nonneg hq (sq_nonneg v))
  by_contra! hh
  have h3 := mul_pos (sub_pos.mpr hh) (show 0 < r * |u| * |v| + (p * u^2 + q * v^2)/2 by linarith)
  nlinarith only [h1, h3]

noncomputable def update (x a b : E) (c : F) (s : ℝ) : F :=
  (s * ⟪a,x⟫ * ⟪b,x⟫) • c

noncomputable def envelope (x a b : E) (p q : ℝ) : ℝ :=
  (p * ⟪a,x⟫^2 + q * ⟪b,x⟫^2) / 2

noncomputable def cost (a b : E) (p q : ℝ) : ℝ :=
  (p * ‖a‖^2 + q * ‖b‖^2) / 2

noncomputable def mass (a b : E) (c : F) : ℝ := ‖c‖ * ‖a‖ * ‖b‖

theorem unit_bound (x a b : E) (c : F) (s p q : ℝ) (hs : |s| ≤ 1)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (h : ‖c‖^2 ≤ p * q) :
    ‖update x a b c s‖ ≤ envelope x a b p q := by
  rw [update, norm_smul, Real.norm_eq_abs, abs_mul, abs_mul]
  calc
    _ = |s| * (‖c‖ * |⟪a,x⟫| * |⟪b,x⟫|) := by ring
    _ ≤ 1 * (‖c‖ * |⟪a,x⟫| * |⟪b,x⟫|) :=
      mul_le_mul_of_nonneg_right hs
        (mul_nonneg (mul_nonneg (norm_nonneg _) (abs_nonneg _)) (abs_nonneg _))
    _ ≤ _ := by rw [one_mul]; exact product_bound _ _ _ _ _ hp hq h

theorem omission [DecidableEq I] (all kept : Finset I) (hk : kept ⊆ all)
    (x : E) (a b : I → E) (c : I → F) (s p q : I → ℝ)
    (hs : ∀ i ∈ all \ kept, |s i| ≤ 1)
    (hp : ∀ i ∈ all \ kept, 0 ≤ p i) (hq : ∀ i ∈ all \ kept, 0 ≤ q i)
    (h : ∀ i ∈ all \ kept, ‖c i‖^2 ≤ p i * q i) :
    ‖(∑ i ∈ all, update x (a i) (b i) (c i) (s i)) -
      (∑ i ∈ kept, update x (a i) (b i) (c i) (s i))‖ ≤
    ∑ i ∈ all \ kept, envelope x (a i) (b i) (p i) (q i) := by
  rw [← sum_sdiff (f := fun i => update x (a i) (b i) (c i) (s i)) hk, add_sub_cancel_right]
  refine (norm_sum_le _ _).trans (sum_le_sum ?_)
  exact fun i hi => unit_bound _ _ _ _ _ _ _ (hs i hi) (hp i hi) (hq i hi) (h i hi)

omit [InnerProductSpace ℝ E] [NormedSpace ℝ F] in
theorem minimum_trace (a b : E) (c : F) (p q : ℝ)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (h : ‖c‖^2 ≤ p * q) :
    mass a b c ≤ cost a b p q := by
  simpa only [abs_of_nonneg (norm_nonneg _)] using product_bound ‖a‖ ‖b‖ ‖c‖ p q hp hq h

omit [InnerProductSpace ℝ E] [NormedSpace ℝ F] in
theorem attainment (a b : E) (c : F) (ha : a ≠ 0) (hb : b ≠ 0) :
    ∃ p q, 0 ≤ p ∧ 0 ≤ q ∧ ‖c‖^2 = p * q ∧ mass a b c = cost a b p q := by
  have hna := norm_ne_zero_iff.mpr ha
  have hnb := norm_ne_zero_iff.mpr hb
  refine ⟨‖c‖ * ‖b‖ / ‖a‖, ‖c‖ * ‖a‖ / ‖b‖,
    div_nonneg (mul_nonneg (norm_nonneg _) (norm_nonneg _)) (norm_nonneg _),
    div_nonneg (mul_nonneg (norm_nonneg _) (norm_nonneg _)) (norm_nonneg _), ?_, ?_⟩
  · field_simp
    ring
  · unfold mass cost
    field_simp
    ring

/-- A finite distribution with the second moments of a uniform sphere. -/
theorem isotropic (d : ℝ) (Ω : Finset I) (w : I → ℝ) (x : I → E)
    (h : ∀ v : E, ∑ i ∈ Ω, w i * ⟪v,x i⟫^2 = ‖v‖^2 / d)
    (a b : E) (p q : ℝ) :
    (∑ i ∈ Ω, w i * envelope (x i) a b p q) = cost a b p q / d := by
  simp_rw [envelope, mul_div_assoc', mul_add, mul_left_comm (w _) p,
    mul_left_comm (w _) q]
  rw [← sum_div, sum_add_distrib, ← mul_sum, ← mul_sum, h, h, cost]
  ring

/-- Select the omitted indices, all below a common threshold. -/
theorem rank_optimal [DecidableEq I] (u v : Finset I) (w : I → ℝ) (t : ℝ)
    (hc : u.card = v.card)
    (hlo : ∀ i ∈ u \ v, w i ≤ t) (hhi : ∀ i ∈ v \ u, t ≤ w i) :
    ∑ i ∈ u, w i ≤ ∑ i ∈ v, w i := by
  have hn : (u \ v).card = (v \ u).card := by
    have h1 := card_sdiff_add_card u v
    have h2 := card_sdiff_add_card v u
    rw [union_comm] at h1
    rw [hc] at h2
    exact Nat.add_right_cancel (h1.trans h2.symm)
  have hs : ∑ i ∈ u \ v, w i ≤ ∑ i ∈ v \ u, w i := by
    apply le_trans (sum_le_sum hlo)
    rw [sum_const, hn, ← sum_const]
    exact sum_le_sum hhi
  have hx := sum_sdiff (f := w) (inter_subset_left : u ∩ v ⊆ u)
  have hy := sum_sdiff (f := w) (inter_subset_right : u ∩ v ⊆ v)
  rw [show u \ (u ∩ v) = u \ v by ext; simp only [mem_sdiff, mem_inter]; tauto] at hx
  rw [show v \ (u ∩ v) = v \ u by ext; simp only [mem_sdiff, mem_inter]; tauto] at hy
  linarith only [hs,hx,hy]

omit [InnerProductSpace ℝ E] [NormedSpace ℝ F] in
theorem joint_optimal [DecidableEq I] (u v : Finset I) (a b : I → E) (c : I → F)
    (t : ℝ) (p q : I → ℝ) (hc : u.card = v.card)
    (hlo : ∀ i ∈ u \ v, mass (a i) (b i) (c i) ≤ t)
    (hhi : ∀ i ∈ v \ u, t ≤ mass (a i) (b i) (c i))
    (hp : ∀ i ∈ v, 0 ≤ p i) (hq : ∀ i ∈ v, 0 ≤ q i)
    (h : ∀ i ∈ v, ‖c i‖^2 ≤ p i * q i) :
    (∑ i ∈ u, mass (a i) (b i) (c i)) ≤ ∑ i ∈ v, cost (a i) (b i) (p i) (q i) := by
  refine (rank_optimal u v (fun i => mass (a i) (b i) (c i)) t hc hlo hhi).trans ?_
  exact sum_le_sum fun i hi => minimum_trace _ _ _ _ _ (hp i hi) (hq i hi) (h i hi)

end IlmTheory.FoldedProjection
