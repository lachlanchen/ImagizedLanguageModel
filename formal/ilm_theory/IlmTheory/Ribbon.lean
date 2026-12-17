import Mathlib.Data.Int.DivMod
import Mathlib.Algebra.Order.Ring.Basic
import Mathlib.Tactic.Ring

/-!
# Packing a page of independent lines into one convolutional field

A column may carry every channel, vertical position, and skip connection.
Coordinates are integers, so the same statement applies at the very first
and very last columns after extension by zero. The first convolution has
horizontal stride two. All others have stride one. No linearity is needed.
-/

namespace IlmTheory.Ribbon

variable {X : Type*} [Zero X]

/-- Rows are padded to the same horizontal extent. -/
def tile (w g : ℤ) (a : ℤ → ℤ → X) (p : ℤ) : X :=
  if p % (w + g) < w then a (p / (w + g)) (p % (w + g)) else 0

def line (w : ℤ) (a : ℤ → X) (p : ℤ) : X :=
  if 0 ≤ p ∧ p < w then a p else 0

/-- A stencil may include a bias, a nonlinearity and a residual update. -/
abbrev Stencil (Y : Type*) := Y → Y → Y → Y

def applyAt (f : Stencil X) (a : ℤ → X) (i : ℤ) : X :=
  f (a (i-1)) (a i) (a (i+1))

/-- A packed convolution with actual zero guards on the result lattice. -/
def step (w d : ℤ) (f : Stencil X) (a : ℤ → X) (p : ℤ) : X :=
  if p % (w+1) < w then applyAt f a (d*p) else 0

def alone (w d : ℤ) (f : Stencil X) (a : ℤ → X) (p : ℤ) : X :=
  line w (fun i => applyAt f a (d*i)) p

def EqualAt (w g j : ℤ) (a b : ℤ → X) : Prop :=
  ∀ i : ℤ, -1 ≤ i → i ≤ w → a (i + (w+g)*j) = b i

variable {w g j : ℤ}

theorem guard_index (hw : 0 < w) (hg : 0 < g) (j i : ℤ)
    (lo : -1 ≤ i) (hi : i ≤ w) :
    (i + (w+g)*j) % (w+g) < w ↔ 0 ≤ i ∧ i < w := by
  rw [Int.add_mul_emod_self_left]
  by_cases h : 0 ≤ i
  · rw [Int.emod_eq_of_lt h (by omega)]
    exact (and_iff_right h).symm
  · have e : (i + (w+g)) % (w+g) = i + (w+g) :=
      Int.emod_eq_of_lt (by omega) (by omega)
    rw [Int.add_emod_self] at e
    rw [e]
    omega

theorem woven (hw : 0 < w) (hg : 0 < g) (j : ℤ) (a : ℤ → ℤ → X) :
    EqualAt w g j (tile w g a) (line w (a j)) := by
  intro i lo hi
  unfold tile line
  simp only [guard_index hw hg j i lo hi]
  split
  · rename_i h
    rw [Int.add_mul_emod_self_left, Int.emod_eq_of_lt h.1 (by omega),
      Int.add_mul_ediv_left _ _ (by omega : w+g ≠ 0),
      Int.ediv_eq_zero_of_lt h.1 (by omega), zero_add]
  · rfl

theorem isolated {d : ℤ} {a b : ℤ → X} (hw : 0 < w) (hd : 0 < d)
    (same : EqualAt (d*w) d j a b) (f : Stencil X) :
    EqualAt w 1 j (step w d f a) (alone w d f b) := by
  intro i lo hi
  unfold step alone line
  simp only [guard_index hw (by decide : (0:ℤ) < 1) j i lo hi]
  split
  · rename_i h
    have low := Int.mul_nonneg hd.le h.1
    have high := Int.mul_lt_mul_of_pos_left h.2 hd
    unfold applyAt
    rw [show d*(i+(w+1)*j)-1 = d*i-1+(d*w+d)*j by ring,
        show d*(i+(w+1)*j)+1 = d*i+1+(d*w+d)*j by ring,
        show d*(i+(w+1)*j) = d*i+(d*w+d)*j by ring,
        same _ (by omega) (by omega), same _ (by omega) (by omega),
        same _ (by omega) (by omega)]
  · rfl

def stack (op : Stencil X → (ℤ → X) → ℤ → X) (fs : List (Stencil X))
    (x : ℤ → X) := fs.foldl (fun a f => op f a) x

theorem remain {a b : ℤ → X} (hw : 0 < w) (fs : List (Stencil X))
    (h : EqualAt w 1 j a b) :
    EqualAt w 1 j (stack (step w 1) fs a) (stack (alone w 1) fs b) := by
  induction fs generalizing a b with
  | nil => exact h
  | cons f _ ih =>
    exact ih (isolated hw (by decide : (0:ℤ)<1) (by simpa using h) f)

/-- Any subsequent deterministic function of all live columns, including a
predicted set of cut positions and a nonlinear reader, receives the same input. -/
theorem readout {Y : Type*} (hw : 0 < w) (a : ℤ → ℤ → X) (j : ℤ)
    (f : Stencil X) (fs : List (Stencil X))
    (read : ((i : ℤ) → 0 ≤ i → i < w → X) → Y) :
    read (fun i _ _ => stack (step w 1) fs
       (step w 2 f (tile (2*w) 2 a)) (i+(w+1)*j)) =
    read (fun i _ _ => stack (alone w 1) fs
       (alone w 2 f (line (2*w) (a j))) i) := by
  have h := remain hw fs (isolated hw (by decide : (0:ℤ)<2)
      (woven (by omega : 0 < 2*w) (by decide : (0:ℤ)<2) j a) f)
  apply congrArg read
  funext i lo hi
  exact h i (by omega) (by omega)

/-- Leaving a gap in the input but letting a bias reach that gap at the
first hidden layer already changes a boundary value at the second layer. -/
theorem input_gap_alone_fails :
    let f : Stencil ℤ := fun _ _ _ => 1
    let v : ℤ → ℤ := fun _ => 0
    let left : Stencil ℤ := fun x _ _ => x
    applyAt left (applyAt f v) 0 ≠ applyAt left (alone 1 2 f v) 0 := by
  decide

end IlmTheory.Ribbon

#print axioms IlmTheory.Ribbon.guard_index
#print axioms IlmTheory.Ribbon.woven
#print axioms IlmTheory.Ribbon.isolated
#print axioms IlmTheory.Ribbon.remain
#print axioms IlmTheory.Ribbon.readout
#print axioms IlmTheory.Ribbon.input_gap_alone_fails
