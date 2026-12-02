import Mathlib

/-! # Comparing pictured arguments at aligned predicates

Use one position posterior per marked predicate and role (actor or undergoer).
Choose a common finite alphabet of the exact word bitmaps on the two pages,
including their dimensions. Each page has its own position type and ink map.
An absent argument has its own outcome. Compare the same role across clauses.
-/

namespace EventArgumentInk
open scoped BigOperators
noncomputable section

variable {Pos Ink : Type*} [Fintype Pos] [Fintype Ink] [DecidableEq Ink]

/-- Mass of every position whose key equals the requested outcome. -/
def pool (key : Pos → Ink) (p : Pos → ℝ) (k : Ink) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i => key i = k), p i

def tv (p q : Pos → ℝ) : ℝ := (∑ i, |p i - q i|) / 2

/-- Pooling both finite mass functions by the same map contracts half-L1.
For different layouts a common input can be the tagged union of positions,
with each posterior extended by zero on the other page. -/
theorem tv_pool_le (key : Pos → Ink) (p q : Pos → ℝ) :
    tv (pool key p) (pool key q) ≤ tv p q := by
  unfold tv
  apply div_le_div_of_nonneg_right _ (by norm_num)
  calc
    ∑ k, |pool key p k - pool key q k| ≤ ∑ k, pool key (fun i => |p i - q i|) k := by
      apply Finset.sum_le_sum
      intro k _
      unfold pool
      rw [← Finset.sum_sub_distrib]
      exact Finset.abs_sum_le_sum_abs _ _
    _ = _ := Finset.sum_fiberwise _ key _

/-- A normalized finite estimate for one role. -/
structure Posterior (α : Type*) [Fintype α] where
  mass : α → ℝ
  nonneg : ∀ i, 0 ≤ mass i
  total : ∑ i, mass i = 1

/-- Repeated word images share a bin. Only the absent position maps to none. -/
def rolePosterior (ink : Pos → Ink) (p : Posterior (Option Pos)) :
    Posterior (Option Ink) where
  mass := pool (Option.map ink) p.mass
  nonneg _ := Finset.sum_nonneg (fun i _ => p.nonneg i)
  total := (Finset.sum_fiberwise _ (Option.map ink) p.mass).trans p.total

theorem rolePosterior_none (ink : Pos → Ink) (p : Posterior (Option Pos)) :
    (rolePosterior ink p).mass none = p.mass none := by
  classical
  simp [rolePosterior, pool, Finset.sum_filter, Fintype.sum_option]

/-- A lower bound measured at a designated position also holds for its pooled
key, even if the same bitmap occurs at other positions. -/
theorem position_le_rolePosterior (ink : Pos → Ink) (p : Posterior (Option Pos))
    (i : Option Pos) : p.mass i ≤ (rolePosterior ink p).mass (i.map ink) := by
  apply Finset.single_le_sum (fun j _ => p.nonneg j)
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ i, rfl⟩

variable {Key : Type*} [Fintype Key]

private theorem tv_eq_one_sub_overlap (p q : Posterior Key) :
    tv p.mass q.mass = 1 - ∑ k, min (p.mass k) (q.mass k) := by
  have pointwise (a b : ℝ) : |a - b| = a + b - 2 * min a b := by
    rcases le_total a b with h | h
    · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
      ring
    · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
      ring
  simp only [tv, pointwise, Finset.sum_sub_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, p.total, q.total]
  ring

/-- Instantiate p and q with the separately pooled role posteriors. If both
assign high mass to the same key, their shared mass bounds TV from above. -/
theorem same_endpoint_upper (p q : Posterior Key) (x : Key) {εs εt : ℝ}
    (hs : 1 - εs ≤ p.mass x) (ht : 1 - εt ≤ q.mass x) :
    tv p.mass q.mass ≤ max εs εt := by
  have shared : 1 - max εs εt ≤ min (p.mass x) (q.mass x) := by
    exact le_min ((sub_le_sub_left (le_max_left _ _) 1).trans hs)
      ((sub_le_sub_left (le_max_right _ _) 1).trans ht)
  have overlap := Finset.single_le_sum (f := fun k => min (p.mass k) (q.mass k))
    (fun k _ => le_min (p.nonneg k) (q.nonneg k)) (Finset.mem_univ x)
  rw [tv_eq_one_sub_overlap]
  linarith

/-- If the designated keys differ, TV loses at most the two off-endpoint
masses from one. Distinct people with identical printed names share a key,
so distinguishing them requires evidence beyond this bound. -/
theorem distinct_endpoints_lower (p q : Posterior Key) {x y : Key} (hxy : x ≠ y)
    {εs εt : ℝ} (hs : 1 - εs ≤ p.mass x) (ht : 1 - εt ≤ q.mass y) :
    max 0 (1 - εs - εt) ≤ tv p.mass q.mass := by
  classical
  apply max_le
  · unfold tv
    positivity
  · have wrong := Finset.single_le_sum (f := q.mass) (fun k _ => q.nonneg k)
      (Finset.mem_erase.mpr ⟨hxy, Finset.mem_univ x⟩ : x ∈ Finset.univ.erase y)
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ y), q.total] at wrong
    have overlap : ∑ k, min (p.mass k) (q.mass k) ≤ 1 - p.mass x + q.mass x := calc
      _ = (∑ k ∈ Finset.univ.erase x, min (p.mass k) (q.mass k)) +
          min (p.mass x) (q.mass x) := (Finset.sum_erase_add _ _ (Finset.mem_univ x)).symm
      _ ≤ (∑ k ∈ Finset.univ.erase x, p.mass k) + q.mass x :=
        add_le_add (Finset.sum_le_sum (fun k _ => min_le_left _ _)) (min_le_right _ _)
      _ = _ := by rw [Finset.sum_erase_eq_sub (Finset.mem_univ x), p.total]
    rw [tv_eq_one_sub_overlap]
    linarith

#print axioms tv_pool_le
#print axioms rolePosterior
#print axioms rolePosterior_none
#print axioms position_le_rolePosterior
#print axioms same_endpoint_upper
#print axioms distinct_endpoints_lower

end
end EventArgumentInk
