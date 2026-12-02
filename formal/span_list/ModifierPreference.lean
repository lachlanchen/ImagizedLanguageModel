import Mathlib

namespace ModifierPreference

/-- In two pictured prompts that exchange the requested operations, u and v
are the reader's score for A minus its score for B. Their mean includes the
shared intercept. Their signed half-difference measures sensitivity to the edit.
This condition is necessary and sufficient for strict preference in both directions. -/
theorem reciprocal_iff (u v : ℝ) :
    (0 < u ∧ v < 0) ↔ |(u + v) / 2| < (u - v) / 2 := by
  rw [abs_lt]
  constructor <;> rintro ⟨h₁, h₂⟩ <;> constructor <;> linarith

/-- Separate the comparison of the two intended operations from competition
by all other operations. The conjunction exactly characterises two unique winners. -/
theorem both_winners {I : Type*} {a b : I} (different : a ≠ b)
    (s t : I → ℝ) :
    ((∀ i, i ≠ a → s i < s a) ∧ (∀ i, i ≠ b → t i < t b)) ↔
    (|(s a - s b + (t a - t b)) / 2| < ((s a - s b) - (t a - t b)) / 2 ∧
     ∀ i, i ≠ a → i ≠ b → s i < s a ∧ t i < t b) := by
  rw [← reciprocal_iff]
  constructor
  · rintro ⟨h, k⟩
    exact ⟨⟨sub_pos.mpr (h b different.symm), sub_neg.mpr (k a different)⟩,
      fun i ha hb => ⟨h i ha, k i hb⟩⟩
  · rintro ⟨⟨h, k⟩, others⟩
    constructor
    · intro i ha
      by_cases hb : i = b
      · simpa [hb] using (sub_pos.mp h : s b < s a)
      · exact (others i ha hb).1
    · intro i hb
      by_cases ha : i = a
      · simpa [ha] using (sub_neg.mp k : t a < t b)
      · exact (others i ha hb).2

end ModifierPreference

#print axioms ModifierPreference.reciprocal_iff
#print axioms ModifierPreference.both_winners
