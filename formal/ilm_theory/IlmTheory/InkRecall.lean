import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# A second use of a recurrent visual encoder

A gain on a key or value folds into a row before rotary position mixing.
A gain on the gated product folds into a column of the contraction. An
adaptation limited to these gains can fail to recover an earlier linear
map. The last results concern the map itself, not downstream accuracy.
-/

namespace IlmTheory.InkRecall
open Finset

variable {I J B X : Type*}

noncomputable def linear (s : Finset I) (w : J → I → ℝ) (x : I → ℝ) (j : J) :=
  ∑ i ∈ s, w j i * x i

theorem scale_after (s : Finset I) (w : J → I → ℝ) (d : J → ℝ) (x : I → ℝ) :
    (fun j => d j * linear s w x j) = linear s (fun j i => d j * w j i) x := by
  funext j
  simp only [linear, mul_sum, mul_assoc]

theorem scale_before (s : Finset I) (w : J → I → ℝ) (d : I → ℝ) (x : I → ℝ) :
    linear s w (fun i => d i * x i) = linear s (fun j i => w j i * d i) x := by
  funext j
  simp only [linear, mul_assoc]

/-- Permit arbitrary nonlinear stages between applications of a block. -/
theorem repeat_fold (raw compiled : B → X → X) (same : ∀ b x, raw b x = compiled b x)
    (calls : List B) (x : X) :
    calls.foldl (fun y b => raw b y) x = calls.foldl (fun y b => compiled b y) x := by
  induction calls generalizing x with
  | nil => rfl
  | cons b bs ih => simp only [List.foldl_cons, same b, ih]

/-- If two requests use the same frozen weight but only one may scale it,
the two effective coefficients are independently prescribable exactly when
the first is nonzero or both are zero. -/
theorem shared_gain (x y : ℝ) :
    (∃ d : ℝ, d * x = y) ↔ x ≠ 0 ∨ y = 0 := by
  constructor
  · rintro ⟨d, rfl⟩
    by_cases h : x = 0
    · right; simp [h]
    exact Or.inl h
  · rintro (h | rfl)
    · exact ⟨y/x, div_mul_cancel₀ y h⟩
    exact ⟨0, zero_mul x⟩

noncomputable def error (s : Finset I) (x y : I → ℝ) (d : ℝ) :=
  ∑ i ∈ s, (y i - d * x i)^2

noncomputable def dot (s : Finset I) (x y : I → ℝ) :=
  ∑ i ∈ s, x i * y i

theorem scale_error (s : Finset I) (x y : I → ℝ) (d : ℝ) :
    error s x y d = dot s y y - 2*d*dot s x y + d^2*dot s x x := by
  unfold dot error
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

theorem minimum_error (s : Finset I) (x y : I → ℝ) (d : ℝ) (pos : 0 < dot s x x) :
    error s x y (dot s x y / dot s x x) ≤ error s x y d := by
  rw [scale_error, scale_error]
  generalize dot s x x = a at *
  generalize dot s x y = b
  generalize dot s y y = c
  have h : 0 ≤ (d * a - b)^2 / a := div_nonneg (sq_nonneg _) pos.le
  apply sub_nonneg.mp
  convert h using 1
  field_simp
  ring

/-- One nonzero minor rules out recovery even by an unconstrained gain. -/
theorem lost_direction (s : Finset I) (x y : I → ℝ) (i j : I)
    (hi : i ∈ s) (hj : j ∈ s) (minor : x i * y j ≠ x j * y i) (d : ℝ) :
    0 < error s x y d := by
  have lower (k : I) (h : k ∈ s) : (y k - d*x k)^2 ≤ error s x y d :=
    single_le_sum (f := fun t => (y t-d*x t)^2) (fun _ _ => sq_nonneg _) h
  by_contra! hn
  have equal (k : I) (h : k ∈ s) : y k = d*x k := by nlinarith [lower k h]
  apply minor
  rw [equal i hi, equal j hj]
  ring

/-- A repeated block may require incompatible gains in its first and
second contexts. Exact price of the best shared scale for two quadratics. -/
theorem shared_gap (a b p q d : ℝ) (hp : 0 < p + q) :
    p*(d-a)^2 + q*(d-b)^2 =
      p*q/(p+q)*(a-b)^2 + (p+q)*(d-(p*a+q*b)/(p+q))^2 := by
  field_simp
  ring

/-- Scaling horizontal and vertical channels differently does not commute
with the first coordinate of a rotation that mixes them. -/
theorem cannot_swap (a b c s u v : ℝ) (different : a ≠ b)
    (mix : s ≠ 0) (ink : v ≠ 0) :
    a*u*c - b*v*s ≠ a*(u*c-v*s) := by
  intro h
  have h0 := mul_ne_zero (mul_ne_zero (sub_ne_zero.mpr different) ink) mix
  apply h0
  linarith

end IlmTheory.InkRecall
