import Mathlib

namespace NaturalPassage

/-- A decoder with an optical atlas and copy locations assigns the sum of all
action weights yielding the requested bitmap. If there is no such action, no
training of the action scores can assign the bitmap positive probability. -/
theorem absent_image {A I : Type*} [Fintype A] [DecidableEq I] (emit : A → I)
    (mass : A → ℝ) (target : I) (missing : ∀ a, emit a ≠ target) :
    (∑ a, if emit a = target then mass a else 0) = 0 := by
  simp [missing]

/-- For an additive boundary score and fixed end, retaining a best prefix start
is exact. Applying this at each end recovers the global optimum over intervals. -/
theorem prefix_scan {n : ℕ} (left right : Fin n → ℝ) (best : Fin n → Fin n)
    (valid : ∀ j, best j ≤ j)
    (hprefix : ∀ i j, i ≤ j → left i ≤ left (best j))
    (finish : Fin n)
    (bestEnd : ∀ j, left (best j) + right j ≤ left (best finish) + right finish) :
    best finish ≤ finish ∧ ∀ i j, i ≤ j →
      left i + right j ≤ left (best finish) + right finish := by
  refine ⟨valid finish, ?_⟩
  intro i j hij
  exact le_trans (add_le_add_right (hprefix i j hij) (right j)) (bestEnd j)

#print axioms absent_image
#print axioms prefix_scan

end NaturalPassage
