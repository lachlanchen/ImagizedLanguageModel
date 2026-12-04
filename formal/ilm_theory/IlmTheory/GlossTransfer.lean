import IlmTheory.Graph

/-!
# Transferring a comparison of two pictured glosses

The English candidate vectors are fixed across the privileged translation query and the
optical query. For cosine scores the vectors supplied here have already been normalized.
A strict comparison models a credit with ties counted as failures.
-/

namespace IlmTheory.GlossTransfer

open RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Own minus competing candidate score, as measured within one usage. -/
def glossMargin (q own rival : E) : ℝ := ⟪q, own⟫ - ⟪q, rival⟫

/-- Only displacement along the difference of the fixed glosses changes the signed margin. -/
theorem gloss_margin_change (u v a b : E) :
    glossMargin v a b - glossMargin u a b = ⟪v - u, a - b⟫ := by
  simp only [glossMargin, inner_sub_left, inner_sub_right]
  ring

/-- Exact simultaneous strict correctness. The second usage prefers the opposite candidate. -/
theorem paired_transfer_iff (u₁ u₂ v₁ v₂ a b : E) :
    (0 < glossMargin v₁ a b ∧ 0 < glossMargin v₂ b a) ↔
      (-glossMargin u₁ a b < ⟪v₁ - u₁, a - b⟫ ∧
       ⟪v₂ - u₂, a - b⟫ < glossMargin u₂ b a) := by
  have h₁ := gloss_margin_change u₁ v₁ a b
  have h₂ := gloss_margin_change u₂ v₂ b a
  rw [← neg_sub a b, inner_neg_right] at h₂
  constructor <;> rintro ⟨h, k⟩ <;> constructor <;> linarith

/-- Bounding each displacement by its own teacher margin keeps both choices strictly correct. -/
theorem paired_transfer_of_norm_bounds (u₁ u₂ v₁ v₂ a b : E)
    (h₁ : ‖v₁ - u₁‖ * ‖a - b‖ < glossMargin u₁ a b)
    (h₂ : ‖v₂ - u₂‖ * ‖b - a‖ < glossMargin u₂ b a) :
    0 < glossMargin v₁ a b ∧ 0 < glossMargin v₂ b a := by
  simp only [glossMargin, ← inner_sub_right] at *
  exact ⟨IlmTheory.Graph.stable_of_margin _ _ _ _ le_rfl h₁,
         IlmTheory.Graph.stable_of_margin _ _ _ _ le_rfl h₂⟩

/-- The orthogonal projection of the teacher query onto the gloss tie hyperplane. -/
noncomputable def tieQuery (u d : E) : E := u - (⟪u, d⟫ / ‖d‖ ^ 2) • d

/-- For distinct gloss vectors the displayed perturbation gives an exact tie. -/
theorem projected_query_ties (u d : E) (hd : d ≠ 0) : ⟪tieQuery u d, d⟫ = 0 := by
  rw [tieQuery, inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
  field_simp [norm_ne_zero_iff.mpr hd]

/-- The ambient distance to this tie is the absolute teacher margin divided by the gloss distance. -/
theorem projected_tie_distance (u d : E) (hd : d ≠ 0) :
    ‖tieQuery u d - u‖ = |⟪u, d⟫| / ‖d‖ := by
  have h : tieQuery u d - u = -((⟪u, d⟫ / ‖d‖ ^ 2) • d) := by unfold tieQuery; abel
  rw [h, norm_neg, norm_smul, Real.norm_eq_abs, abs_div, abs_of_nonneg (show 0 ≤ ‖d‖ ^ 2 by positivity)]
  field_simp [norm_ne_zero_iff.mpr hd]
  ring

/-- Every ambient perturbation that reaches a tie is at least as long as the displayed projection. -/
theorem projection_nearest_tie (u v d : E) (hd : d ≠ 0) (hv : ⟪v, d⟫ = 0) :
    ‖tieQuery u d - u‖ ≤ ‖v - u‖ := by
  rw [projected_tie_distance u d hd, div_le_iff₀ (norm_pos_iff.mpr hd)]
  have bound := abs_real_inner_le_norm (v - u) d
  rwa [inner_sub_left, hv, zero_sub, abs_neg] at bound

end IlmTheory.GlossTransfer
