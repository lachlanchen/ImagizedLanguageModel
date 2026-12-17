import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# What changes when a reader is given a different question?

The coordinates below may index a list of sampled sites (with repetitions) or
the entire common set of eligible intervals. A statement about the hidden
field is applied one channel at a time. A statement about score margins
applies directly to the scalar, possibly nonlinear, score at each interval.
-/

open Finset
open scoped Classical
noncomputable section

namespace IlmTheory.QuestionChange

variable {I : Type*} [Fintype I]

def average (z : I → ℝ) : ℝ := (∑ i, z i) / Fintype.card I

def shift (x y : I → ℝ) (i : I) : ℝ :=
  x i - y i - average (fun j => x j - y j)

def energy (x y : I → ℝ) : ℝ := ∑ i, shift x y i ^ 2

section Sites
variable [Nonempty I]

private theorem sum_avg (z : I → ℝ) :
    (∑ _i : I, average z) = ∑ i, z i := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [sum_const, card_univ, nsmul_eq_mul, average, mul_div_cancel₀ _ hn]

theorem sum_shift (x y : I → ℝ) : ∑ i, shift x y i = 0 := by
  unfold shift
  rw [sum_sub_distrib, sum_avg, sub_self]

theorem offsets (x y page : I → ℝ) (a b : ℝ) :
    shift (fun i => x i + page i + a) (fun i => y i + page i + b) = shift x y := by
  let z := fun j => x j - y j
  let w := fun j => x j + page j + a - (y j + page j + b)
  have hn : (Fintype.card I : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have d : ∑ i, w i = (∑ i, z i) + (Fintype.card I : ℝ) * (a-b) := by
    have e : w = fun i => z i + (a-b) := by funext i; dsimp [w,z]; ring
    rw [e, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul]
  have m : average w = average z + (a-b) := by
    unfold average
    rw [d, add_div, mul_div_cancel_left₀ _ hn]
  funext i
  change w i - average w = z i - average z
  rw [m]
  dsimp [w,z]
  ring

/-- Over two questions the statistic is a complete test for additive separation. -/
theorem zero_iff_additive (x y : I → ℝ) :
    (∀ i, shift x y i = 0) ↔
      ∃ (page : I → ℝ) (a b : ℝ), (∀ i, x i = page i + a) ∧ (∀ i, y i = page i + b) := by
  constructor
  · intro h
    refine ⟨y, average (fun j => x j - y j), 0, ?_, by simp⟩
    intro i
    have e := h i
    unfold shift at e
    linarith
  · rintro ⟨p,a,b,hx,hy⟩ i
    rw [funext hx, funext hy]
    simp [shift, average]

/-- The discarded offset is exactly the best scalar fit to the difference. -/
theorem residual (x y : I → ℝ) (c : ℝ) :
    ∑ i, (x i - y i - c)^2 =
      energy x y + (Fintype.card I : ℝ) * (average (fun j => x j - y j) - c)^2 := by
  let d := average (fun j => x j - y j) - c
  calc
    _ = ∑ i, (shift x y i ^ 2 + 2*d*shift x y i + d^2) := by
      apply sum_congr rfl
      intro i _
      dsimp [shift,d]
      ring
    _ = _ := by
      unfold energy
      rw [sum_add_distrib,sum_add_distrib,← mul_sum,sum_shift,mul_zero,add_zero,
        sum_const,card_univ,nsmul_eq_mul]

end Sites

theorem exchange (x y : I → ℝ) (i j : I) :
    shift x y i - shift x y j = x i + y j - (x j + y i) := by
  unfold shift
  ring

/-- A margin m at both correct addresses requires energy at least 2*m^2.
The bound is tight when two centered scores are m and -m, with zeros elsewhere. -/
theorem required_energy (x y : I → ℝ) (i j : I) (ij : i ≠ j)
    (m : ℝ) (hm : 0 ≤ m) (a : x j + m ≤ x i) (b : y i + m ≤ y j) :
    2*m^2 ≤ energy x y := by
  have h : 2*m ≤ shift x y i - shift x y j := by rw [exchange]; linarith
  have s := sq_le_sq' (by linarith : -(shift x y i - shift x y j) ≤ 2*m) h
  have e : (∑ k ∈ ({i,j} : Finset I), shift x y k ^ 2) ≤ energy x y := by
    apply sum_le_sum_of_subset_of_nonneg (subset_univ _)
    intro k _ _
    exact sq_nonneg _
  rw [sum_pair ij] at e
  nlinarith [sq_nonneg (shift x y i + shift x y j)]

/-- Tight even with nonnegative scalar scores. For a positive m each
question prefers a different address by m. -/
theorem sharp (m : ℝ) :
    energy (fun k : Bool => if k then m else 0)
      (fun k : Bool => if k then 0 else m) = 2*m^2 := by
  simp [energy, shift, average, Fintype.sum_bool]
  ring

/-- This is the cross entropy used when the eligible set is nonempty. Weights are
the aggregated teacher probabilities. Logits already include inverse temperature. -/
def guidance (E : Finset I) (teacher z : I → ℝ) : ℝ :=
  ∑ i ∈ E, teacher i * (Real.log (∑ j ∈ E, Real.exp (z j)) - z i)

omit [Fintype I] in
/-- Scores off E (in particular every accepted answer) are unconstrained.
The student is normalized over E even where the sparse teacher has no route. -/
theorem guidance_invariant (E : Finset I) (u x y : I → ℝ) (c : ℝ)
    (h : ∀ i ∈ E, y i = x i + c) : guidance E u y = guidance E u x := by
  unfold guidance
  apply sum_congr rfl
  intro i hi
  have z : 0 < ∑ j ∈ E, Real.exp (x j) :=
    sum_pos (fun j _ => Real.exp_pos _) ⟨i,hi⟩
  have sum : (∑ j ∈ E, Real.exp (y j)) = (∑ j ∈ E, Real.exp (x j)) * Real.exp c := by
    rw [sum_mul]
    exact sum_congr rfl (fun j hj => by rw [h j hj,Real.exp_add])
  rw [sum,Real.log_mul z.ne' (Real.exp_pos c).ne', Real.log_exp, h i hi]
  ring

omit [Fintype I] in
/-- Moving any one accepted score leaves the training penalty constant. -/
theorem accepted_free (E : Finset I) (u x : I → ℝ) (k : I) (hk : k ∉ E) (v : ℝ) :
    guidance E u (fun i => if i = k then v else x i) = guidance E u x := by
  apply guidance_invariant E u x _ 0
  intro i hi
  have ne : i ≠ k := by rintro rfl; contradiction
  simp [ne]

end IlmTheory.QuestionChange
