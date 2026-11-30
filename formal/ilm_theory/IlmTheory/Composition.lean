import Mathlib.LinearAlgebra.FiniteDimensional
import Mathlib.Tactic

/-!
# Signs built from parts (E4, E20)

A lexicon that reads a sign through its parts has as many free values as there
are parts, however many signs are built from them; and any two such lexicons
that agree on the parts agree on every sign, seen or not. This is why a shape
reader has something to say about a character the text never showed.
-/

namespace IlmTheory

open Finset

/-- Predictors that are linear in `K` part values span at most `K` dimensions,
whatever the number `N` of signs. -/
theorem part_predictors_dim {K N : ℕ} (φ : (Fin K → ℝ) →ₗ[ℝ] (Fin N → ℝ)) :
    FiniteDimensional.finrank ℝ (LinearMap.range φ) ≤ K := by
  have h := LinearMap.finrank_range_le φ
  simpa using h

/-- A value assigned to a sign by adding up the values of its parts. -/
def partSum {P S : Type*} [Fintype P] (uses : S → P → ℝ) (g : P → ℝ) (c : S) : ℝ :=
  ∑ k, uses c k * g k

/-- Two part-based readers that agree on every part agree on every sign,
including signs neither has met. -/
theorem parts_determine_signs {P S : Type*} [Fintype P] (uses : S → P → ℝ) {g g' : P → ℝ}
    (h : ∀ k, g k = g' k) (c : S) : partSum uses g c = partSum uses g' c := by
  unfold partSum
  exact Finset.sum_congr rfl fun k _ => by rw [h k]

/-- Changing the value of one part moves every sign that uses it, by the amount
of its use, and no other sign. -/
theorem part_update_transfers {P S : Type*} [Fintype P] [DecidableEq P] (uses : S → P → ℝ)
    (g : P → ℝ) (k : P) (δ : ℝ) (c : S) :
    partSum uses (Function.update g k (g k + δ)) c = partSum uses g c + uses c k * δ := by
  unfold partSum
  have : ∀ j, uses c j * Function.update g k (g k + δ) j
      = uses c j * g j + (if j = k then uses c k * δ else 0) := by
    intro j
    by_cases hj : j = k
    · subst hj; simp [mul_add]
    · simp [Function.update_noteq hj, hj]
  simp_rw [this, Finset.sum_add_distrib]
  simp

end IlmTheory
