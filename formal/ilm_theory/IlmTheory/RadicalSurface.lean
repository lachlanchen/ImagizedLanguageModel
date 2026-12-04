import IlmTheory.Routes
import IlmTheory.Counts

/-! Whole opening texts obtained by binding a radical in a FIT template. -/

namespace IlmTheory.RadicalSurface

open IlmTheory.Routes (endpointMass)
open scoped BigOperators

variable {R T G : Type*} [Fintype R] [Fintype T] [DecidableEq G]

/-- Count smoothing has unit mass even for a radical with zero observations. -/
theorem conditional_total (c p : T → ℝ) (n : ℝ) (hc : ∑ t, c t = n)
    (hp : ∑ t, p t = 1) (hd : n + 8 ≠ 0) :
    ∑ t, (c t + 8 * p t) / (n + 8) = 1 := by
  rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, hp, hc, mul_one, div_self hd]

/-- Pushing each conditional template through its rendering and then mixing
the radicals retains total mass, including collisions between templates. -/
theorem bound_surface_total [Fintype G] (q : R → ℝ) (c : R → T → ℝ) (p : T → ℝ)
    (n : R → ℝ) (render : R → T → G) (hq : ∑ r, q r = 1)
    (hp : ∑ t, p t = 1) (hc : ∀ r, ∑ t, c r t = n r) (hn : ∀ r, n r + 8 ≠ 0) :
    ∑ g, ∑ r, q r * endpointMass (fun t => (c r t + 8 * p t) / (n r + 8)) (render r) g = 1 := by
  apply IlmTheory.mixture_normalised _ _ hq
  intro r
  unfold endpointMass
  rw [Finset.sum_comm]
  simpa using conditional_total (c r) p (n r) (hc r) hp (hn r)

/-- Literal prior contributions factor before rendering. Count corrections
and variable-prior contributions still aggregate into that same output. -/
theorem sparse_surface (q : R → ℝ) (c : R → T → ℝ) (p : T → ℝ) (n : R → ℝ)
    (render : R → T → G) (literal : T → Prop) [DecidablePred literal] (text : T → G)
    (fixed : ∀ t, literal t → ∀ r, render r t = text t) (g : G) :
    (∑ r, q r * endpointMass (fun t => (c r t + 8 * p t) / (n r + 8)) (render r) g) =
    (∑ r, 8 * q r / (n r + 8)) * endpointMass (fun t => if literal t then p t else 0) text g +
    (∑ r, q r / (n r + 8) * endpointMass (c r) (render r) g) +
    (∑ r, 8 * q r / (n r + 8) * endpointMass (fun t => if literal t then 0 else p t) (render r) g) := by
  rw [Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro r _
  unfold endpointMass
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro t _
  by_cases h : literal t
  · rw [fixed t h r]
    by_cases e : text t = g <;> simp [h, e, div_eq_mul_inv]
    ring
  · by_cases e : render r t = g <;> simp [h, e, div_eq_mul_inv]
    ring

omit [DecidableEq G] in
/-- To certify a MAP result it suffices to dominate the touched strings and
one largest remaining literal prior. All remaining scores share the same β. -/
theorem certify_sparse_mode (p correction : G → ℝ) (touched : G → Prop) (β : ℝ)
    (βnonneg : 0 ≤ β) (winner largest : G) (outside : ∀ g, ¬touched g → correction g = 0)
    (prior_top : ∀ g, ¬touched g → p g ≤ p largest)
    (bound : β * p largest ≤ β * p winner + correction winner)
    (inside : ∀ g, touched g → β * p g + correction g ≤ β * p winner + correction winner) :
    ∀ g, β * p g + correction g ≤ β * p winner + correction winner := by
  intro g
  by_cases h : touched g
  · exact inside g h
  · rw [outside g h, add_zero]
    exact (mul_le_mul_of_nonneg_left (prior_top g h) βnonneg).trans bound

end IlmTheory.RadicalSurface
