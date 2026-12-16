import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Order inside a copied strip

One coordinate of the first, summary and final images is fixed. A run of
d+3 images has d+1 interior positions, numbered from 0 to d. The reader
keeps both endpoints and changes only the middle image. All inputs to
this analysis are normalized byte intensities, before learned projection.
-/

open Finset
noncomputable section

namespace IlmTheory.StripOrder

def c (d j : ℕ) : ℝ := 2 * (j : ℝ) - d

def tilt (d : ℕ) (x : ℕ → ℝ) : ℝ :=
  ∑ j ∈ range (d+1), c d j * x j

def ordinary (d : ℕ) (a b : ℝ) (x : ℕ → ℝ) : ℝ :=
  (a + b + ∑ j ∈ range (d+1), x j) / (d+3 : ℝ)

def scale (d : ℕ) : ℝ := 4 * d * (d+3 : ℝ)

def view (d : ℕ) (a b : ℝ) (x : ℕ → ℝ) : ℝ :=
  ordinary d a b x + tilt d x / scale d

def weight (d j : ℕ) : ℝ := 1 + c d j / (4 * (d : ℝ))

private theorem dpos {d : ℕ} (hd : 1 ≤ d) : 0 < (d : ℝ) := by
  exact_mod_cast (show 0 < d by omega)

private theorem partial_sum (d k : ℕ) :
    (∑ j ∈ range k, c d j) = k * ((k : ℝ) - 1 - d) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [sum_range_succ, ih]
    unfold c
    push_cast
    ring

theorem centered (d : ℕ) : (∑ j ∈ range (d+1), c d j) = 0 := by
  rw [partial_sum]
  push_cast
  ring

theorem total_mass (d : ℕ) :
    2 + (∑ j ∈ range (d+1), weight d j) = d + (3 : ℝ) := by
  simp only [weight, sum_add_distrib, ← sum_div, centered, zero_div, sum_const, card_range, nsmul_eq_mul]
  push_cast
  ring

theorem weight_bounds {d j : ℕ} (hd : 1 ≤ d) (hj : j ≤ d) :
    3 / 4 ≤ weight d j ∧ weight d j ≤ 5 / 4 := by
  have le : (j : ℝ) ≤ d := by exact_mod_cast hj
  unfold weight c
  have den : 0 < 4 * (d : ℝ) := by positivity
  constructor
  · have r : -(1/4) ≤ (2 * (j : ℝ) - d)/(4 * d) := (le_div_iff₀ den).2 (by linarith)
    linarith
  · have r : (2 * (j : ℝ) - d)/(4 * d) ≤ 1/4 := (div_le_iff₀ den).2 (by linarith)
    linarith

theorem form {d : ℕ} (_hd : 1 ≤ d) (a b : ℝ) (x : ℕ → ℝ) :
    view d a b x = (a + b + ∑ j ∈ range (d+1), weight d j * x j) / (d + (3 : ℝ)) := by
  simp only [weight, add_mul, one_mul, div_mul_eq_mul_div, sum_add_distrib, ← sum_div,
    view, ordinary, tilt, scale]
  field_simp
  ring

/-- A gain above the mean can occur only on the positive half of the ramp. -/
private theorem interior_gain {d : ℕ} (hd : 1 ≤ d) (x : ℕ → ℝ)
    (hx : ∀ j ≤ d, 0 ≤ x j ∧ x j ≤ 1) : tilt d x ≤ d * ((d : ℝ) + 3) / 4 := by
  let k := d/2 + 1
  have cut : (∑ j ∈ range (d+1), if j < k then c d j else 0) =
      ∑ j ∈ range k, c d j := by
    rw [← sum_filter]
    have inter : (range (d+1)).filter (fun j => j < k) = range k := by
      ext j
      simp only [mem_filter, mem_range]
      omega
    rw [inter]
  have coarse : tilt d x ≤
      ∑ j ∈ range (d+1), (c d j - if j < k then c d j else 0) := by
    apply sum_le_sum
    intro j hj
    obtain ⟨nn, one⟩ := hx j (Nat.lt_succ_iff.mp (mem_range.mp hj))
    by_cases h : j < k
    · have le : 2*j ≤ d := by omega
      have nonpos : c d j ≤ 0 := sub_nonpos.mpr (by exact_mod_cast le)
      simp only [if_pos h, sub_self]
      exact mul_nonpos_of_nonpos_of_nonneg nonpos nn
    · have le : d ≤ 2*j := by omega
      have pos : 0 ≤ c d j := sub_nonneg.mpr (by exact_mod_cast le)
      simp only [if_neg h, sub_zero]
      exact mul_le_of_le_one_right pos one
  rw [sum_sub_distrib, centered, cut, partial_sum] at coarse
  have le : (1 : ℝ) ≤ d := by exact_mod_cast hd
  nlinarith [sq_nonneg (2*(k : ℝ) - (d : ℝ) - 1)]

theorem movement {d : ℕ} (hd : 1 ≤ d) (a b : ℝ) (x : ℕ → ℝ)
    (hx : ∀ j ≤ d, 0 ≤ x j ∧ x j ≤ 1) :
    |view d a b x - ordinary d a b x| ≤ 1/16 := by
  have h₁ := interior_gain hd x hx
  have h₂ := interior_gain hd (fun i => 1 - x i) (by
    intro j hj
    obtain ⟨h, g⟩ := hx j hj
    dsimp
    constructor <;> linarith)
  simp only [tilt, mul_sub, mul_one, sum_sub_distrib, centered] at h₂
  rw [view, add_sub_cancel_left, abs_div, abs_of_pos (show 0 < scale d by unfold scale; positivity)]
  rw [div_le_iff₀ (show 0 < scale d by unfold scale; positivity), abs_le]
  unfold scale tilt
  unfold tilt at h₁
  constructor <;> linarith

/-- End to end, d gaps must fit in the permitted interval.
This applies to any sorted list of the weights. -/
theorem spacing_limit {d : ℕ} (w : ℕ → ℝ) {gap : ℝ}
    (interval : ∀ i ≤ d, 3/4 ≤ w i ∧ w i ≤ 5/4)
    (separation : ∀ i < d, gap ≤ w (i+1) - w i) :
    d * gap ≤ 1/2 := by
  have step : ∀ k ≤ d, w 0 + k*gap ≤ w k := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      intro hk
      have previous := ih (by omega)
      have next := separation k hk
      push_cast
      linarith
  have a := (interval 0 (by omega)).1
  have b := (interval d (le_refl d)).2
  linarith [step d (le_refl d)]

theorem uniform_spacing {d : ℕ} (hd : 1 ≤ d) (i : ℕ) :
    weight d (i+1) - weight d i = 1/(2*(d : ℝ)) := by
  have nev : (d : ℝ) ≠ 0 := ne_of_gt (dpos hd)
  unfold weight c
  push_cast
  field_simp [nev]
  ring

/-- Exchange the two specified indices. -/
def swap (x : ℕ → ℝ) (i j k : ℕ) :=
  if k = i then x j else if k = j then x i else x k

private theorem swapped_sum {d i j : ℕ} (hi : i ≤ d) (hj : j ≤ d)
    (w x : ℕ → ℝ) :
    (∑ k ∈ range (d+1), w k * swap x i j k) =
      (∑ k ∈ range (d+1), w k * x k) + (w j - w i)*(x i - x j) := by
  have change : ∀ k, w k * swap x i j k =
      w k * x k + (if k = i then w i * (x j - x i) else 0) +
        (if k = j then w j * (x i - x j) else 0) := by
    intro k
    unfold swap
    by_cases left : k = i
    · subst k
      by_cases h : i = j
      · subst i
        simp
      · simp [h]
        ring
    · by_cases h : k = j
      · subst k
        simp [left]
        ring
      · simp [left,h]
  simp_rw [change]
  simp only [sum_add_distrib, sum_ite_eq', mem_range, Nat.lt_succ_iff, hi, hj, if_true]
  ring

theorem ordinary_invariant {d i j : ℕ} (hi : i ≤ d) (hj : j ≤ d)
    (a b : ℝ) (x : ℕ → ℝ) :
    ordinary d a b (swap x i j) = ordinary d a b x := by
  have h := swapped_sum hi hj (fun _ => 1) x
  simp at h
  simp only [ordinary,h]

theorem swap_gap {d i j : ℕ} (hi : i ≤ d) (hj : j ≤ d)
    (a b : ℝ) (x : ℕ → ℝ) :
    view d a b (swap x i j) - view d a b x =
      (2*((j : ℝ) - i) * (x i - x j)) / scale d := by
  unfold view tilt
  rw [ordinary_invariant hi hj, swapped_sum hi hj (c d) x]
  rw [show c d j - c d i = 2*((j : ℝ) - i) by unfold c; ring, add_div]
  ring

/-- The new scalar channel separates any distinct interior values. -/
theorem swap_visible {d i j : ℕ} (h : i < j) (hj : j ≤ d)
    (a b : ℝ) (x : ℕ → ℝ) (hx : x i ≠ x j) :
    view d a b (swap x i j) ≠ view d a b x := by
  apply sub_ne_zero.mp
  rw [swap_gap (by omega) hj]
  have positive : (i : ℝ) < j := by exact_mod_cast h
  have size := dpos (d:=d) (by omega)
  exact div_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num)
    (ne_of_gt (sub_pos.mpr positive))) (sub_ne_zero.mpr hx))
    (by unfold scale; positivity)


/-- Rigorous separation after a bounded numerical perturbation of both means.
Byte evidence and the rounding error budget are explicit hypotheses. -/
theorem finite_separation {d i j : ℕ} (h : i < j) (hj : j ≤ d) (hd : d ≤ 179)
    (a b : ℝ) (x : ℕ → ℝ) (hx : 1/255 ≤ |x i - x j|)
    (z z' : ℝ) (e : |z - view d a b x| ≤ 1/33500000)
    (e' : |z' - view d a b (swap x i j)| ≤ 1/33500000) : z ≠ z' := by
  have size := dpos (d:=d) (by omega)
  have large : (d : ℝ) ≤ 179 := by exact_mod_cast hd
  have up : scale d ≤ 4 * 179 * (182 : ℝ) := by
    unfold scale
    nlinarith
  have delta : (i : ℝ) + 1 ≤ j := by exact_mod_cast (show i + 1 ≤ j from h)
  have pos : 0 < scale d := by unfold scale; positivity
  have bound : 2/33500000 < |view d a b (swap x i j) - view d a b x| := by
    rw [swap_gap (by omega) hj, abs_div, abs_of_pos pos, ← not_le, div_le_iff₀ pos,
        abs_mul, abs_of_pos (show 0 < 2*((j : ℝ)-i) by linarith)]
    nlinarith [mul_le_mul (show (2 : ℝ) ≤ 2*((j : ℝ)-i) by linarith) hx
      (by norm_num) (by linarith)]
  intro same
  subst z'
  exact (not_le_of_gt bound) (by
    rw [abs_le]
    rw [abs_le] at e e'
    constructor <;> linarith)

theorem rounding_budget :
    (1:ℝ) / 2^25 + 1/2^53 < 1/33500000 := by norm_num

/-- Even an exact first moment can miss a reversal of four inner marks. -/
theorem surviving_reversal :
    let x : ℕ → ℝ := fun i => if i = 1 then 3/255 else if i = 3 then 1/255 else 0
    let y : ℕ → ℝ := fun i => x (3-i)
    x 0 ≠ y 0 ∧ view 3 0 0 x = view 3 0 0 y := by
  norm_num [view,ordinary,tilt,scale,c,sum_range_succ]

theorem sharp_movement :
    let x : ℕ → ℝ := fun j => j
    view 1 0 0 x - ordinary 1 0 0 x = 1/16 := by
  norm_num [view,ordinary,tilt,scale,c,sum_range_succ]

end IlmTheory.StripOrder

end
