/-
A page as a camera gives it.

Four things happen to a page between the paper and the reader: the light on it is
uneven, the sensor adds grain, the lens blurs, and the page lies at a tilt. Each
has one property that undoes it, and each property is proved here.

* Light multiplies, so the ratio of a pixel to its ground does not depend on it.
* Grain is alike nowhere and print is alike across a stroke, so averaging shrinks
  the grain and leaves the stroke.
* Blur is symmetric, so the place where an edge is half as dark as the stroke does
  not move.
* A tilt mixes rows of print with rows of ground, and mixing can only blunt the
  profile of the rows; the level page has the sharpest one.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Interval.Finset
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.Mul
import Mathlib.Order.Interval.Finset.Basic
import Mathlib.Tactic

open scoped BigOperators

namespace IlmTheory.Camera

/-! ### Light -/

/-- **Uneven light cancels.** A pixel of paper with reflectance `paper` and a pixel
of print with reflectance `p`, both under light `L`: the share by which the print is
darker than its ground is the same under any light. -/
theorem lighting_cancels {L : ℝ} (paper p : ℝ) (hL : 0 < L) :
    (L * paper - L * p) / (L * paper) = (paper - p) / paper := by
  rw [← mul_sub, mul_div_mul_left _ _ hL.ne']

/-- The share is between nothing and all when print reflects no more than paper. -/
theorem ink_share_in_unit {paper p : ℝ} (hpaper : 0 < paper) (h0 : 0 ≤ p) (h1 : p ≤ paper) :
    0 ≤ (paper - p) / paper ∧ (paper - p) / paper ≤ 1 := by
  constructor
  · exact div_nonneg (by linarith) hpaper.le
  · rw [div_le_one hpaper]
    linarith

/-! ### Grain -/

variable {ι : Type*}

/-- **Smoothing leaves a stroke as it is.** Where the print is the same over the
window, a weighted average with weights that sum to one returns it unchanged. -/
theorem smoothing_keeps_flat_print (s : Finset ι) (w : ι → ℝ) (c : ℝ)
    (h1 : ∑ i in s, w i = 1) : ∑ i in s, w i * c = c := by
  rw [← Finset.sum_mul, h1, one_mul]

/-- Smoothing is linear: the smoothed page is the smoothed print plus the smoothed grain. -/
theorem smoothing_is_linear (s : Finset ι) (w print grain : ι → ℝ) :
    ∑ i in s, w i * (print i + grain i) = ∑ i in s, w i * print i + ∑ i in s, w i * grain i := by
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- Smoothing never makes grain larger than its largest value. -/
theorem smoothing_never_amplifies (s : Finset ι) (w e : ι → ℝ) {b : ℝ}
    (hw : ∀ i ∈ s, 0 ≤ w i) (h1 : ∑ i in s, w i = 1) (he : ∀ i ∈ s, |e i| ≤ b) :
    |∑ i in s, w i * e i| ≤ b := by
  calc |∑ i in s, w i * e i| ≤ ∑ i in s, |w i * e i| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i in s, w i * |e i| := Finset.sum_congr rfl (fun i hi => by rw [abs_mul, abs_of_nonneg (hw i hi)])
    _ ≤ ∑ i in s, w i * b := Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (he i hi) (hw i hi))
    _ = b := smoothing_keeps_flat_print s w b h1

/-- **Averaging shrinks grain.** The variance of a weighted sum of independent grains
of variance `v` is `v` times the sum of the squared weights. With weights that sum to
one and none above `m`, that sum is at most `m`: an even average over `n` pixels
leaves a share `1 / n` of the variance. -/
theorem grain_falls (s : Finset ι) (w : ι → ℝ) {m : ℝ}
    (hw : ∀ i ∈ s, 0 ≤ w i) (h1 : ∑ i in s, w i = 1) (hm : ∀ i ∈ s, w i ≤ m) :
    ∑ i in s, w i ^ 2 ≤ m := by
  calc ∑ i in s, w i ^ 2 = ∑ i in s, w i * w i := Finset.sum_congr rfl (fun i _ => by ring)
    _ ≤ ∑ i in s, w i * m := Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hm i hi) (hw i hi))
    _ = m := smoothing_keeps_flat_print s w m h1

/-- An even average over `n` pixels: the sum of squared weights is exactly `1 / n`. -/
theorem even_average_grain (n : ℕ) (hn : 0 < n) :
    ∑ _i in Finset.range n, ((1 : ℝ) / n) ^ 2 = 1 / n := by
  have h : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  field_simp
  ring

/-! ### Blur -/

/-- A step of ink: nothing left of the edge, full from the edge on. -/
def step (x : ℤ) : ℝ := if 0 ≤ x then 1 else 0

/-- A page blurred by a kernel `k` of reach `r`. -/
def blurred (k : ℤ → ℝ) (r : ℕ) (page : ℤ → ℝ) (x : ℤ) : ℝ :=
  ∑ j in Finset.Icc (-(r : ℤ)) r, k j * page (x - j)

/-- **Blur does not move the half-height crossing.** Under any symmetric blur of
total one, the last pixel of ground and the first pixel of the stroke are together
exactly as dark as one full pixel: one is as far below half as the other is above.
A floor at half height therefore finds the edge where it was, however wide the blur. -/
theorem half_height_stays (k : ℤ → ℝ) (r : ℕ) (hsym : ∀ j, k (-j) = k j)
    (h1 : ∑ j in Finset.Icc (-(r : ℤ)) r, k j = 1) :
    blurred k r step (-1) + blurred k r step 0 = 1 := by
  unfold blurred
  have hneg : ∑ j in Finset.Icc (-(r : ℤ)) r, k j * step (-1 - j)
      = ∑ j in Finset.Icc (-(r : ℤ)) r, k j * step (j - 1) := by
    refine Finset.sum_equiv (Equiv.neg ℤ) ?_ ?_
    · intro j
      simp only [Finset.mem_Icc, Equiv.neg_apply]
      constructor <;> rintro ⟨a, b⟩ <;> constructor <;> omega
    · intro j _
      simp only [Equiv.neg_apply]
      rw [hsym]
      congr 2
      ring
  rw [hneg, ← Finset.sum_add_distrib, ← h1]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  have : step (j - 1) + step (0 - j) = 1 := by
    unfold step
    by_cases h : 0 ≤ j - 1
    · have h' : ¬ (0 ≤ 0 - j) := by omega
      rw [if_pos h, if_neg h', add_zero]
    · have h' : 0 ≤ 0 - j := by omega
      rw [if_neg h, if_pos h', zero_add]
  rw [← mul_add, this, mul_one]

/-! ### Tilt -/

/-- A weighted mean squared is at most the weighted mean of the squares. -/
theorem sq_mean_le_mean_sq (s : Finset ι) (w x : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (h1 : ∑ i in s, w i = 1) :
    (∑ i in s, w i * x i) ^ 2 ≤ ∑ i in s, w i * x i ^ 2 := by
  have h := (Even.convexOn_pow (𝕜 := ℝ) (n := 2) even_two).map_sum_le hw h1
    (fun i _ => Set.mem_univ (x i))
  simpa only [smul_eq_mul] using h

/-- **A tilt can only blunt the rows.** On a level page each row of the profile is a
row of the print. Tilted, each row is a mix of the level rows (weights `a i j`: the
share of level row `j` that falls into row `i`; every row is made up of shares that
sum to one, and every level row is shared out completely). Then the profile's energy,
the sum of its squares, is no greater than on the level page. The level page is
found as the turn under which the rows are sharpest. -/
theorem tilt_blunts_rows {κ : Type*} (rows : Finset ι) (level : Finset κ) (a : ι → κ → ℝ)
    (p : κ → ℝ) (ha : ∀ i ∈ rows, ∀ j ∈ level, 0 ≤ a i j)
    (hrow : ∀ i ∈ rows, ∑ j in level, a i j = 1)
    (hcol : ∀ j ∈ level, ∑ i in rows, a i j = 1) :
    ∑ i in rows, (∑ j in level, a i j * p j) ^ 2 ≤ ∑ j in level, p j ^ 2 := by
  calc ∑ i in rows, (∑ j in level, a i j * p j) ^ 2
      ≤ ∑ i in rows, ∑ j in level, a i j * p j ^ 2 :=
        Finset.sum_le_sum (fun i hi => sq_mean_le_mean_sq level (a i) p (ha i hi) (hrow i hi))
    _ = ∑ j in level, ∑ i in rows, a i j * p j ^ 2 := Finset.sum_comm
    _ = ∑ j in level, p j ^ 2 := by
        refine Finset.sum_congr rfl (fun j hj => ?_)
        rw [← Finset.sum_mul, hcol j hj, one_mul]

/-! ### Stray gaps -/

/-- **How wide a stray gap is does not matter.** With gaps capped at `c`, two gaps
that are both at least `c` wide count the same: a speck far from the print cannot
move the cut between letter gaps and word gaps by being farther away. -/
theorem cap_forgets_how_wide {g g' c : ℝ} (hg : c ≤ g) (hg' : c ≤ g') : min g c = min g' c := by
  rw [min_eq_right hg, min_eq_right hg']

/-- A gap below the cap is left as it is. -/
theorem cap_keeps_the_rest {g c : ℝ} (hg : g ≤ c) : min g c = g := min_eq_left hg

end IlmTheory.Camera
