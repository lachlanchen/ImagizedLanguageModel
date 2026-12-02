import Mathlib

namespace VisualInventory

/-- The overview of a structured image is the sum of the optical codes of its
visible row labels. Each label occurs once. Its order on the page is immaterial. -/
noncomputable def signal {K V : Type*} [AddCommMonoid V]
    (key : K → V) (visible : Finset K) : V := ∑ i ∈ visible, key i

/-- If all candidate inventories are separated by at least gap, any perturbation
smaller than half the gap leaves the true inventory strictly nearest. This bound
applies to a projected key code as well as to the raw optical measurements. -/
theorem strictly_nearest {K V : Type*} [NormedAddCommGroup V]
    (key : K → V) (actual other : Finset K) (observed : V) (gap : ℝ)
    (apart : gap ≤ dist (signal key actual) (signal key other))
    (noise : dist (signal key actual) observed < gap / 2) :
    dist observed (signal key actual) < dist observed (signal key other) := by
  have tri := dist_triangle (signal key actual) observed (signal key other)
  rw [dist_comm observed (signal key actual)]
  linarith

/-- When two label sets have identical summary, a deterministic inference rule
reading only that summary has to return the same decision on both pages. -/
theorem presence_collision {K V : Type*} [AddCommMonoid V]
    (key : K → V) (a b : Finset K) (read : V → Bool)
    (same : signal key a = signal key b) :
    ¬ (read (signal key a) = true ∧ read (signal key b) = false) := by
  rw [same]
  simp

/-- Distinct physical pointers may still be bound to exchanged labels. -/
theorem distinct_pointers_can_misattribute :
    ([true, false] : List Bool).Nodup ∧
    List.zip [false, true] [true, false] ≠ List.zip [false, true] [false, true] := by
  decide

#print axioms strictly_nearest
#print axioms presence_collision
#print axioms distinct_pointers_can_misattribute

end VisualInventory
