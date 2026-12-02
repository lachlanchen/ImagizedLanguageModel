import Mathlib

namespace SubjectSurface
open scoped BigOperators
noncomputable section
variable {A S : Type*} [Fintype A] [DecidableEq S]

/-- Addresses producing exactly the same sequence of word images are one visible action. -/
def mass (ink : A → S) (p : A → ℝ) (s : S) : ℝ :=
  ∑ a, if ink a = s then p a else 0

/-- Expected 0-1 error, up to the common total mass of the addresses. -/
def error (ink : A → S) (p : A → ℝ) (s : S) : ℝ :=
  ∑ a, if ink a = s then 0 else p a

theorem error_add_mass (ink : A → S) (p : A → ℝ) (s : S) :
    error ink p s + mass ink p s = ∑ a, p a := by
  unfold error mass
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro a _
  by_cases h : ink a = s <;> simp [h]

theorem minimizes_error_iff (ink : A → S) (p : A → ℝ) (s : S) :
    (∀ t, error ink p s ≤ error ink p t) ↔ (∀ t, mass ink p t ≤ mass ink p s) := by
  constructor <;> intro h t <;> specialize h t <;>
    linarith [error_add_mass ink p s, error_add_mass ink p t]

theorem address_regret (ink : A → S) (p : A → ℝ) (a : A) (s : S) :
    error ink p (ink a) - error ink p s = mass ink p s - mass ink p (ink a) := by
  linarith [error_add_mass ink p (ink a), error_add_mass ink p s]

theorem own_mass_le (ink : A → S) (p : A → ℝ) (hp : ∀ a, 0 ≤ p a) (a : A) :
    p a ≤ mass ink p (ink a) := by
  classical
  unfold mass
  have h := Finset.single_le_sum (f := fun b : A => if ink b = ink a then p b else 0)
    (s := Finset.univ) (fun b _ => by by_cases h : ink b = ink a <;> simp [h, hp]) (Finset.mem_univ a)
  simpa using h

/-- The largest single address cannot lose by more than the winning surface's
mass outside any one representative of that surface. -/
theorem excess_le_other_mass (ink : A → S) (p : A → ℝ) (hp : ∀ a, 0 ≤ p a)
    (best rep : A) (h : p rep ≤ p best) :
    error ink p (ink best) - error ink p (ink rep) ≤ mass ink p (ink rep) - p rep := by
  rw [address_regret]
  linarith [own_mass_le ink p hp best]

/-- A model-optimal surface has at most twice the uniform *surface* calibration
error in excess error under the population law. Address calibration is not assumed. -/
theorem true_excess (ink : A → S) (truth fitted : A → ℝ) (selected other : S) (ε : ℝ)
    (bound : ∀ s, |mass ink fitted s - mass ink truth s| ≤ ε)
    (selects : mass ink fitted other ≤ mass ink fitted selected) :
    error ink truth selected - error ink truth other ≤ 2 * ε := by
  have hs := (abs_le.mp (bound selected)).2
  have ho := (abs_le.mp (bound other)).1
  linarith [error_add_mass ink truth selected, error_add_mass ink truth other]

#print axioms error_add_mass
#print axioms minimizes_error_iff
#print axioms address_regret
#print axioms own_mass_le
#print axioms excess_le_other_mass
#print axioms true_excess
end
end SubjectSurface
