import IlmTheory.AnswerDirection

/-!
# How much predictive error comes from grouping glyphs?

The student assigns masses to visual sites. A forecast is shared by all
marks assigned to one site. Its targets may come from any second view.
Allow empty sites, fractional shares and zero-weight marks. All statements
are about the auxiliary real-valued objective, with the visual features
and teacher fixed.
-/

namespace IlmTheory.GlyphPooling
open scoped RealInnerProductSpace
open Finset IlmTheory.AnswerDirection

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {I A : Type*}

/-- One site receives proportion w of the target mass at each mark. -/
noncomputable def receive (s : Finset I) (w : I → ℝ) (v : I → E) : E :=
  ∑ i ∈ s, w i • v i

noncomputable def cost (s : Finset I) (w : I → ℝ) (v : I → E) (z : E) : ℝ :=
  ∑ i ∈ s, w i * (1 - ⟪z, v i⟫)

noncomputable def variation (s : Finset I) (w : I → ℝ) (v : I → E) : ℝ :=
  (∑ i ∈ s, w i) - ‖receive s w v‖

theorem decomposition (s : Finset I) (w : I → ℝ) (v : I → E) (z : E) :
    cost s w v z = variation s w v + (‖receive s w v‖ - ⟪z, receive s w v⟫) := by
  simp only [cost, variation, receive, inner_sum, real_inner_smul_right, mul_sub,
    mul_one, sum_sub_distrib]
  ring

theorem variation_le (s : Finset I) (w : I → ℝ) (v : I → E) (z : E) (hz : ‖z‖ ≤ 1) :
    variation s w v ≤ cost s w v z := by
  rw [decomposition]
  exact le_add_of_nonneg_right <| sub_nonneg.mpr <|
    (real_inner_le_norm z _).trans
      ((mul_le_mul_of_nonneg_right hz (norm_nonneg _)).trans_eq (one_mul _))

theorem sharp (s : Finset I) (w : I → ℝ) (v : I → E) :
    ∃ z : E, ‖z‖ ≤ 1 ∧ cost s w v z = variation s w v := by
  refine ⟨_, point_feasible (receive s w v), ?_⟩
  rw [decomposition, point_attains, sub_self, add_zero]

theorem nonnegative (s : Finset I) (w : I → ℝ) (v : I → E)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hv : ∀ i ∈ s, w i = 0 ∨ ‖v i‖ ≤ 1) :
    0 ≤ variation s w v := by
  obtain ⟨z, hz, rfl'⟩ := sharp s w v
  rw [← rfl']
  apply sum_nonneg
  intro i hi
  rcases hv i hi with h | h
  · simp [h]
  · exact mul_nonneg (hw i hi) (sub_nonneg.mpr ((real_inner_le_norm z _).trans
      ((mul_le_mul_of_nonneg_right hz (norm_nonneg _)).trans ((one_mul _).le.trans h))))

/-- Express the unavoidable term through pairwise disagreements of
targets. The denominator-free form also holds on empty sites. -/
theorem conflicts (s : Finset I) (w : I → ℝ) (v : I → E)
    (hv : ∀ i ∈ s, w i = 0 ∨ ‖v i‖ = 1) :
    (∑ i ∈ s, ∑ j ∈ s, w i * w j * ‖v i - v j‖ ^ 2) =
      2 * ((∑ i ∈ s, w i) + ‖receive s w v‖) * variation s w v := by
  calc
    _ = ∑ i ∈ s, ∑ j ∈ s, (2 * (w i * w j) - 2 * (w i * (w j * ⟪v i, v j⟫))) := by
      apply sum_congr rfl
      intro i hi
      apply sum_congr rfl
      intro j hj
      rcases hv i hi with h | h
      · simp [h]
      rcases hv j hj with g | g
      · simp [g]
      rw [norm_sub_sq_real, h, g]
      ring
    _ = 2 * ((∑ i ∈ s, w i) * (∑ i ∈ s, w i)) -
        2 * ⟪receive s w v, receive s w v⟫ := by
      simp only [receive, sum_inner, real_inner_smul_left, inner_sum, real_inner_smul_right,
        sum_mul, mul_sum, sum_sub_distrib]
      simp only [real_inner_comm, mul_left_comm, mul_comm]
    _ = _ := by rw [real_inner_self_eq_norm_sq, variation]; ring

omit [InnerProductSpace ℝ E] in
/-- Splitting one group changes the optimum by the triangle defect. -/
theorem split (mass a : ℝ) (u v : E) :
    (mass - ‖u + v‖) - ((a - ‖u‖) + (mass - a - ‖v‖)) = ‖u‖ + ‖v‖ - ‖u + v‖ ∧
    0 ≤ ‖u‖ + ‖v‖ - ‖u + v‖ := by
  exact ⟨by ring, sub_nonneg.mpr (norm_add_le u v)⟩

/-- For a fixed collection of forecasts, route all the movable mass
of one mark to a single allowed site. Keep a share at home. This
cannot cost more than distributing the movable mass fractionally. -/
theorem hard_route (a : Finset A) (ha : a.Nonempty) (w : A → ℝ)
    (hw : ∀ j ∈ a, 0 ≤ w j) (unit : ∑ j ∈ a, w j = 1)
    (h : ℝ) (hh : h ≤ 1) (home : E) (z : A → E) (v : E) :
    ∃ k ∈ a, h * (1 - ⟪home, v⟫) + (1 - h) * (1 - ⟪z k, v⟫) ≤
      h * (1 - ⟪home, v⟫) + (1 - h) * ∑ j ∈ a, w j * (1 - ⟪z j, v⟫) := by
  obtain ⟨k, hk, opt⟩ := exists_max_image a (fun j => ⟪z j, v⟫) ha
  refine ⟨k, hk, add_le_add_left (mul_le_mul_of_nonneg_left ?_ (sub_nonneg.mpr hh)) _⟩
  calc
    _ = ∑ j ∈ a, w j * (1 - ⟪z k, v⟫) := by rw [← sum_mul, unit, one_mul]
    _ ≤ _ := sum_le_sum fun j hj => mul_le_mul_of_nonneg_left
      (sub_le_sub_left (opt j hj) _) (hw j hj)

end IlmTheory.GlyphPooling
