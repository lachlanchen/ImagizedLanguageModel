import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Logic.Function.Iterate
import Mathlib.Order.Monotone.Basic
import Mathlib.Tactic

/-!
# Reading with shape and context together (E19)

A reader that picks the most probable sign given both its image and the text
already read is right at least as often as any reader that uses only one of
the two. When the text already read is the reader's own output, accuracy feeds
back on itself: accuracy out is a monotone function of accuracy in, and a fixed
point of that map splits readers into those that stay below it and those that
stay above. That fixed point is a threshold of reading.
-/

namespace IlmTheory

open Finset

variable {C X H : Type*} [Fintype X] [Fintype H]

/-- Shape and context together are at least as accurate as shape alone. `p c x h`
is the joint probability of sign `c`, image `x` and context `h`; `b` picks a most
probable sign given both; `d` is any rule that sees the image only. -/
theorem shape_and_context_ge_shape (p : C → X → H → ℝ) (d : X → C) (b : X → H → C)
    (hb : ∀ x h c, p c x h ≤ p (b x h) x h) :
    ∑ x, ∑ h, p (d x) x h ≤ ∑ x, ∑ h, p (b x h) x h :=
  Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun h _ => hb x h (d x)

/-- Shape and context together are at least as accurate as context alone. -/
theorem shape_and_context_ge_context (p : C → X → H → ℝ) (d : H → C) (b : X → H → C)
    (hb : ∀ x h c, p c x h ≤ p (b x h) x h) :
    ∑ x, ∑ h, p (d h) x h ≤ ∑ x, ∑ h, p (b x h) x h :=
  Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun h _ => hb x h (d h)

/-- A reader that starts at or below a fixed point of the feedback map never
rises above it. -/
theorem reading_stays_below {F : ℝ → ℝ} (hF : Monotone F) {a u : ℝ} (hu : F u = u)
    (ha : a ≤ u) (n : ℕ) : F^[n] a ≤ u := by
  induction n generalizing a with
  | zero => simpa using ha
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    exact ih ((hF ha).trans_eq hu)

/-- A reader that starts at or above a fixed point never falls below it. -/
theorem reading_stays_above {F : ℝ → ℝ} (hF : Monotone F) {a u : ℝ} (hu : F u = u)
    (ha : u ≤ a) (n : ℕ) : u ≤ F^[n] a := by
  induction n generalizing a with
  | zero => simpa using ha
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    exact ih (hu.symm.trans_le (hF ha))

/-- Once context helps (`a ≤ F a`), each further pass helps at least as much. -/
theorem reading_rises {F : ℝ → ℝ} (hF : Monotone F) {a : ℝ} (ha : a ≤ F a) (n : ℕ) :
    F^[n] a ≤ F^[n + 1] a := by
  induction n with
  | zero => simpa using ha
  | succ n ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply' (n := n + 1)]
    exact hF ih

/-- Once context hurts (`F a ≤ a`), each further pass hurts at least as much. -/
theorem reading_falls {F : ℝ → ℝ} (hF : Monotone F) {a : ℝ} (ha : F a ≤ a) (n : ℕ) :
    F^[n + 1] a ≤ F^[n] a := by
  induction n with
  | zero => simpa using ha
  | succ n ih =>
    have h1 : F^[n + 1 + 1] a = F (F^[n + 1] a) := Function.iterate_succ_apply' F (n + 1) a
    have h2 : F^[n + 1] a = F (F^[n] a) := Function.iterate_succ_apply' F n a
    rw [h1]
    exact (hF ih).trans_eq h2.symm

end IlmTheory
