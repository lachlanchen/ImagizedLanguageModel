import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# When the requested answer is one picture

A visible answer is a list of pictures and control symbols. Ending is a
decision, so the empty answer is a distinct outcome. For a fixed initial
picture, sum over routes (one drawing and any copy starts). onset is the
whole initial mass of a route, short the part that emits exactly one
picture, halt its conditional chance of stopping. Probabilities need not
exhaust the full tree. Infinite or censored tails may be left unassigned.
-/
open scoped BigOperators
namespace IlmTheory.OnePicture

variable {A X K : Type*}

/-- Drawing one cell or copying an interval of length one does not finish the reply. -/
theorem completed_le_short (routes : Finset A) (short halt : A → ℝ)
    (nonneg : ∀ i ∈ routes, 0 ≤ short i)
    (bounded : ∀ i ∈ routes, halt i ≤ 1) :
    (∑ i ∈ routes, short i * halt i) ≤ ∑ i ∈ routes, short i := by
  apply Finset.sum_le_sum
  intro i h
  exact mul_le_of_le_one_right (nonneg i h) (bounded i h)

/-- Pool copies sharing a continuation state. A different state, such as
a drawing with the same visible pixels, keeps its own stop probability. -/
theorem merge_copies (copies : Finset A) (short halt : A → ℝ) (h d t : ℝ)
    (same : ∀ i ∈ copies, halt i = h) :
    (∑ i ∈ copies, short i * halt i) + d * t =
    (∑ i ∈ copies, short i) * h + d * t := by
  rw [Finset.sum_mul]
  congr 1
  apply Finset.sum_congr rfl
  intro i hi
  rw [same i hi]

/-- A particular longer output can spend at most the first-event mass
left over from the single complete answer, even across segmentations. -/
theorem longer_bound (routes : Finset A) (onset short halt other : A → ℝ)
    (disjoint : ∀ i ∈ routes, other i + short i * halt i ≤ onset i) :
    (∑ i ∈ routes, other i) ≤ (∑ i ∈ routes, onset i) -
      ∑ i ∈ routes, short i * halt i := by
  apply le_sub_iff_add_le.mpr
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum disjoint

/-- When drawings and lifts differ, the short-action favourite can lose
even if it also has the largest single route. The loser here has mass
0.4 × 0.1, the winner has mass 0.18 × 0.9 + 0.12 × 0.8. -/
theorem reversal :
    (0.4 : ℝ) > 0.18 + 0.12 ∧
    (0.4 : ℝ) * 0.1 < 0.18 * 0.9 + 0.12 * 0.8 := by norm_num

/-- A strict lead over inspected rivals and all remaining upper bounds
establishes a unique optimum on the set of one-picture answers. -/
theorem singleton_mode (seen : Finset X) (s a : X → ℝ) (winner : X)
    (upper : ∀ x, s x ≤ a x)
    (scored : ∀ x ∈ seen, x ≠ winner → s x < s winner)
    (unseen : ∀ x ∉ seen, a x < s winner) :
    ∀ x, x ≠ winner → s x < s winner := by
  intro x h
  by_cases hx : x ∈ seen
  · exact scored x hx h
  · exact lt_of_le_of_lt (upper x) (unseen x hx)

/-- A stronger certificate of uniqueness over all finite visible replies.
A longer reply can start with the winning image too. Lookup and field
events are observable. Dropping them changes the conclusion's scope. -/
theorem unrestricted_mode (seen : Finset X) (s p : X → ℝ) (control : K → ℝ)
    (value : List (Sum X K) → ℝ) (winner : X)
    (single : ∀ x, value [.inl x] = s x)
    (beats : ∀ x, x ≠ winner → s x < s winner)
    (finish : value [] < s winner)
    (ctrl : ∀ k rest, value (.inr k :: rest) ≤ control k)
    (small : ∀ k, control k < s winner)
    (split : ∀ x y rest, value (.inl x :: y :: rest) ≤ p x - s x)
    (nonneg : ∀ x, 0 ≤ s x)
    (closed : ∀ x ∈ seen, p x - s x < s winner)
    (openBound : ∀ x ∉ seen, p x < s winner) :
    ∀ w, w ≠ [.inl winner] → value w < value [.inl winner] := by
  intro w hw
  rw [single]
  cases w with
  | nil => exact finish
  | cons event rest =>
    cases event with
    | inr k => exact lt_of_le_of_lt (ctrl k rest) (small k)
    | inl x =>
      cases rest with
      | nil =>
        rw [single]
        exact beats x (fun h => hw (by rw [h]))
      | cons y tail =>
        apply lt_of_le_of_lt (split x y tail)
        by_cases hx : x ∈ seen
        · exact closed x hx
        · exact lt_of_le_of_lt (sub_le_self _ (nonneg x)) (openBound x hx)

end IlmTheory.OnePicture
