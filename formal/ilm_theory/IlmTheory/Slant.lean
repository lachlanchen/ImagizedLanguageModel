/-
The slant of a page.

The eye's frame removes where a sign sits, how large it is and how each axis is
stretched. Slant mixes the axes: a point at height `y` above the centre of the ink
is moved sideways by `t * y`. The reader measures one number on the page (the slope
that best gives a point's `x` from its `y`, pooled over all the ink), and takes it
out. These are the facts that make that exact:

* shearing by `t` adds exactly `t` to the measured number, for one cell, for a page
  of cells, and with any weights;
* whenever a measurement moves with a change in this way, undoing the measured
  amount gives a form that does not depend on the change at all;
* so a page that is the reader's own print, slanted, is returned to that print.
-/
import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

namespace IlmTheory.Slant

open Finset

variable {ι κ : Type*}

/-- Ink at points `k` with weight `w k`, at `x k` and `y k` from the centre of the
ink: the sum of `x * y`. -/
def cross (s : Finset ι) (w x y : ι → ℝ) : ℝ := ∑ k in s, w k * x k * y k

/-- The sum of `y * y`: how tall the ink is. -/
def tall (s : Finset ι) (w y : ι → ℝ) : ℝ := ∑ k in s, w k * y k * y k

/-- **One cell.** Moving every point sideways by `t` times its height adds `t` times
the tallness to the cross sum. -/
theorem cross_shear (s : Finset ι) (w x y : ι → ℝ) (t : ℝ) :
    cross s w (fun k => x k + t * y k) y = cross s w x y + t * tall s w y := by
  unfold cross tall
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun k _ => by ring)

/-- The shear does not move the centre of the ink: heights measured from the centre
sum to nothing, so the sideways moves cancel. -/
theorem shear_keeps_centre (s : Finset ι) (w x y : ι → ℝ) (t : ℝ)
    (hy : ∑ k in s, w k * y k = 0) :
    ∑ k in s, w k * (x k + t * y k) = ∑ k in s, w k * x k := by
  have : ∑ k in s, w k * (x k + t * y k) = ∑ k in s, w k * x k + t * ∑ k in s, w k * y k := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun k _ => by ring)
  rw [this, hy, mul_zero, add_zero]

/-- The slant of a page: cells `i`, each occurring `n i` times, with cross sum `a i`
and tallness `h i`. -/
noncomputable def slant (I : Finset κ) (n a h : κ → ℝ) : ℝ :=
  (∑ i in I, n i * a i) / (∑ i in I, n i * h i)

/-- **A page.** If every cell is sheared by `t`, the page's slant goes up by exactly
`t`, whatever the cells are and however often each occurs. -/
theorem pooled_slant_equivariant (I : Finset κ) (n a h : κ → ℝ) (t : ℝ)
    (hh : ∑ i in I, n i * h i ≠ 0) :
    slant I n (fun i => a i + t * h i) h = slant I n a h + t := by
  unfold slant
  have : ∑ i in I, n i * (a i + t * h i) = ∑ i in I, n i * a i + t * ∑ i in I, n i * h i := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [this, add_div, mul_div_assoc, div_self hh, mul_one]

/-- **Taking the slant out.** Shearing the page back by its measured slant, less the
reference, leaves it with the reference slant. -/
theorem deslanted_page_has_reference_slant (I : Finset κ) (n a h : κ → ℝ) (ref : ℝ)
    (hh : ∑ i in I, n i * h i ≠ 0) :
    slant I n (fun i => a i + (-(slant I n a h - ref)) * h i) h = ref := by
  rw [pooled_slant_equivariant I n a h _ hh]
  ring

/-- **The measurement is exact on the reader's own print.** If the page is print
whose upright slant is the reference, sheared by `t`, the page's slant less the
reference is `t`. -/
theorem slant_measured_exactly (I : Finset κ) (n a h : κ → ℝ) (ref t : ℝ)
    (hh : ∑ i in I, n i * h i ≠ 0) (hup : slant I n a h = ref) :
    slant I n (fun i => a i + t * h i) h - ref = t := by
  rw [pooled_slant_equivariant I n a h t hh, hup]
  ring

/-- **And nearly exact on another face.** If the face's upright slant is within `ε`
of the reference, the measured slant is within `ε` of the true one. -/
theorem slant_measured_within (I : Finset κ) (n a h : κ → ℝ) (ref t ε : ℝ)
    (hh : ∑ i in I, n i * h i ≠ 0) (hup : |slant I n a h - ref| ≤ ε) :
    |(slant I n (fun i => a i + t * h i) h - ref) - t| ≤ ε := by
  rw [pooled_slant_equivariant I n a h t hh]
  have : slant I n a h + t - ref - t = slant I n a h - ref := by ring
  rw [this]
  exact hup

/-- **Undoing what was measured gives a form that does not change.** Let changes `t`
act on things `x` (doing `b` then `a` is doing `a + b`), and let a measurement move
with the change: `est (act t x) = t + est x`. Then undoing the measured amount gives
the same result for `x` and for every changed `x`. Nothing about slant is used: the
same holds for any change that can be measured this way. -/
theorem canonical_form_invariant {G X : Type*} [AddGroup G] (act : G → X → X) (est : X → G)
    (hact : ∀ a b x, act a (act b x) = act (a + b) x)
    (hest : ∀ t x, est (act t x) = t + est x) (t : G) (x : X) :
    act (-(est (act t x))) (act t x) = act (-(est x)) x := by
  rw [hest, hact, neg_add_rev, neg_add_cancel_right]

/-- So anything computed after the undoing (the eye's description, the reading) is
the same for a page and for every slanted copy of it. -/
theorem reading_after_undoing_invariant {G X D : Type*} [AddGroup G] (act : G → X → X)
    (est : X → G) (describe : X → D)
    (hact : ∀ a b x, act a (act b x) = act (a + b) x)
    (hest : ∀ t x, est (act t x) = t + est x) (t : G) (x : X) :
    describe (act (-(est (act t x))) (act t x)) = describe (act (-(est x)) x) := by
  rw [canonical_form_invariant act est hact hest]

/-- The undone form is a fixed point of undoing, when the measurement of a thing
with nothing to undo is zero for it: measuring again finds nothing. -/
theorem undoing_twice {G X : Type*} [AddGroup G] (act : G → X → X) (est : X → G)
    (hest : ∀ t x, est (act t x) = t + est x) (x : X) :
    est (act (-(est x)) x) = 0 := by
  rw [hest, neg_add_cancel]

end IlmTheory.Slant
