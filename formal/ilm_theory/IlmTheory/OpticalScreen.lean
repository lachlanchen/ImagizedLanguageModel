import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Rechecking a picture against rounded keys

Each key has its own precision. The query is rounded once. Unlikely keys
need never be regenerated. The last result about search preserves the entire
set of maximizers, so the reader may abstain in case of a tie.

All errors here are real bounds. The implementation's norm checks and
numerical error budget supply hypotheses, not a formalization of WebAssembly.
-/

namespace IlmTheory.OpticalScreen
open Finset
variable {I K : Type*}

def product (s : Finset I) (x y : I → ℝ) : ℝ := ∑ i ∈ s, x i * y i

def oneNorm (s : Finset I) (x : I → ℝ) : ℝ := ∑ i ∈ s, |x i|

theorem perturb (s : Finset I) (x y u v : I → ℝ) (a b : ℝ)
    (qx : ∀ i ∈ s, |x i - u i| ≤ a) (qy : ∀ i ∈ s, |y i - v i| ≤ b) :
    |product s x y - product s u v| ≤ a * oneNorm s y + oneNorm s u * b := by
  unfold product oneNorm
  rw [← sum_sub_distrib, mul_sum, sum_mul, ← sum_add_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum ?_)
  intro i hi
  have h : x i * y i - u i * v i =
      (x i - u i) * y i + u i * (y i - v i) := by ring
  rw [h]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  exact add_le_add (mul_le_mul_of_nonneg_right (qx i hi) (abs_nonneg _))
    (mul_le_mul_of_nonneg_left (qy i hi) (abs_nonneg _))

/-- For key shift s the query norm in integer units is U and k is 2^(15-s).
The last Q30 unit is reserved for final arithmetic on full descriptors. -/
theorem q30_error (s : Finset I) (x y u v : I → ℝ) (U k score : ℝ)
    (qx : ∀ i ∈ s, |x i - u i| ≤ 1 / 32768)
    (qy : ∀ i ∈ s, |y i - v i| ≤ k / 65536)
    (key : oneNorm s y ≤ 9) (query : oneNorm s u = U / 16384)
    (machine : |score - product s x y| ≤ 1 / 1073741824) :
    |score - product s u v| ≤ (9 * 32768 + U * k + 1) / 1073741824 := by
  have h := perturb s x y u v _ _ qx qy
  rw [query] at h
  refine (abs_sub_le score (product s x y) (product s u v)).trans ?_
  linarith

/-- The integer dot product times the key's power of two has the exact
rounded product in Q30 units. The scale relation is D * c = 65536. -/
theorem scaled (s : Finset I) (U V : I → ℝ) (D c : ℝ)
    (factor : D * c = 65536) :
    1073741824 * product s (fun i => U i / 16384) (fun i => V i * (c / 65536)) =
      c * product s U V ∧ ∀ i, D * (V i * (c / 65536)) = V i := by
  constructor
  · unfold product
    rw [mul_sum, mul_sum]
    exact sum_congr rfl (fun i _ => by ring)
  · intro i
    calc D * (V i * (c / 65536)) = V i * (D * c) / 65536 := by ring
         _ = V i := by rw [factor]; ring

/-- An operation-by-operation absolute budget for a sequential accumulator. -/
theorem accumulator (f : ℕ → ℝ) (e : ℝ) (first : f 0 = 0)
    (step : ∀ i, |f (i+1) - f i| ≤ e) (n : ℕ) : |f n| ≤ n * e := by
  induction n with
  | zero => simp [first]
  | succ n ih =>
    have h := abs_sub_le (f (n+1)) (f n) 0
    simp only [sub_zero] at h
    rw [Nat.cast_succ]
    linarith [step n]

theorem one_unit (f : ℕ → ℝ) (first : f 0 = 0)
    (step : ∀ i, |f (i+1) - f i| ≤ 1 / 70368744177664) :
    |f 64| ≤ 1 / 1073741824 := by
  have h := accumulator f _ first step 64
  exact h.trans (by norm_num)

def Top (p : K → ℝ) (i : K) : Prop := ∀ j, p j ≤ p i
def SelectedTop (keep : K → Prop) (p : K → ℝ) (i : K) : Prop :=
  keep i ∧ ∀ j, keep j → p j ≤ p i

/-- An arbitrary subset of visited keys works if a visited key dominates
each omitted one. Strictness is essential because a tie is a separate outcome. -/
theorem modes (keep : K → Prop) (p : K → ℝ)
    (drop : ∀ j, ¬keep j → ∃ k, keep k ∧ p j < p k) (i : K) :
    Top p i ↔ SelectedTop keep p i := by
  constructor
  · intro h
    refine ⟨?_, fun j _ => h j⟩
    by_contra hx
    obtain ⟨k, _, hk⟩ := drop i hx
    exact (not_lt_of_ge (h k)) hk
  · rintro ⟨_, h⟩ j
    by_cases h' : keep j
    · exact h j h'
    obtain ⟨k, hk, hj⟩ := drop j h'
    exact hj.le.trans (h k hk)

/-- The seed is any retained key, in particular one with largest lower
endpoint. Each other omission is justified by a score already measured. -/
theorem search (p z d : K → ℝ) (keep : K → Prop)
    (interval : ∀ j, |p j - z j| ≤ d j) (seed : K) (hs : keep seed)
    (pruned : ∀ j, ¬keep j →
      z j + d j < z seed - d seed ∨ ∃ k, keep k ∧ z j + d j < p k)
    (i : K) : Top p i ↔ SelectedTop keep p i := by
  apply modes
  intro j hj
  have hu := (abs_le.mp (interval j)).2
  rcases pruned j hj with h | ⟨k, hk, h⟩
  · exact ⟨seed, hs, by linarith [(abs_le.mp (interval seed)).1]⟩
  · exact ⟨k, hk, by linarith⟩

/-- Exact-score agreement for intervals measured in units of 2⁻³⁰.
The provided seed can be any measured maximizer of the lower endpoint. -/
theorem optical (s : Finset I) (x u : I → ℝ) (y v : K → I → ℝ)
    (U : ℝ) (k p : K → ℝ) (keep : K → Prop)
    (hx : ∀ i ∈ s, |x i - u i| ≤ 1 / 32768)
    (hy : ∀ j i, i ∈ s → |y j i - v j i| ≤ k j / 65536)
    (norm : ∀ j, oneNorm s (y j) ≤ 9)
    (total : oneNorm s u = U / 16384)
    (rounding : ∀ j, |p j - product s x (y j)| ≤ 1 / 1073741824)
    (seed : K) (hs : keep seed)
    (pruned : let z := fun j => product s u (v j)
              let d := fun j => (9 * 32768 + U * k j + 1) / 1073741824
              ∀ j, ¬keep j →
                z j + d j < z seed - d seed ∨ ∃ t, keep t ∧ z j + d j < p t)
    (j : K) : Top p j ↔ SelectedTop keep p j :=
  search p _ _ keep
    (fun i => q30_error s x (y i) u (v i) U (k i) (p i)
      hx (hy i) (norm i) total (rounding i))
    seed hs pruned j

/-- A crude upper bound on the sum of absolute products also covers all
partial lane sums in a 64-coordinate signed dot product. -/
theorem ranges : 64 * 16549 * 127 < 2^31 ∧
    64 * 16549 * 127 * 2^10 + (9 * 2^15 + 64 * 16549 * 2^9 + 1) < 2^53 := by decide

/-- Non-strict pruning can lose the distinction between a unique key and
several matching pictures, even with perfect bounds. -/
theorem tie :
    let p : Bool → ℝ := fun _ => 1
    let keep : Bool → Prop := fun i => i = true
    (∀ i, ¬keep i → p i ≤ p true) ∧ Top p false ∧ ¬SelectedTop keep p false := by
  simp [Top, SelectedTop]

/-- The size comparison excludes the keys' pictures, used by both interfaces. -/
theorem payload : 28533 * (64 + 1) = 1854645 ∧
    28533 * (64 + 1) + 124480 * 4 < 3000000 ∧
    28533 * (64 + 1) * 39 < 28533 * (64 * 4) * 10 := by decide

end IlmTheory.OpticalScreen
