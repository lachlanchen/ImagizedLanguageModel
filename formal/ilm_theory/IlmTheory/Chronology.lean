import Mathlib.Data.Real.Basic
import Mathlib.Order.Monotone.Basic
import Mathlib.Tactic

/-!
# The order of stages in time, from likeness alone (E21)

When each stage of a script is copied from the one before, likeness can only
fall along the chain: this is the data-processing inequality read as a property
of a similarity matrix. Two consequences need no dates: the two least similar
stages are the two ends of the chain, and sorting the stages by their similarity
to an end recovers the order.
-/

namespace IlmTheory

/-- Likeness can only fall along a chain of copies. -/
def ChainMonotone (s : ℕ → ℕ → ℝ) : Prop :=
  ∀ i j k, i ≤ j → j ≤ k → s i k ≤ s i j ∧ s i k ≤ s j k

/-- The first and the last stage are the least similar pair. -/
theorem ends_least_similar {s : ℕ → ℕ → ℝ} (hs : ChainMonotone s) {i j n : ℕ} (hij : i ≤ j)
    (hjn : j ≤ n) : s 0 n ≤ s i j := by
  have h1 := (hs 0 i n (Nat.zero_le i) (hij.trans hjn)).2
  have h2 := (hs i j n hij hjn).1
  linarith

/-- Similarity to the first stage falls with distance along the chain. -/
theorem similarity_to_end_falls {s : ℕ → ℕ → ℝ} (hs : ChainMonotone s) {j k : ℕ}
    (hjk : j ≤ k) : s 0 k ≤ s 0 j :=
  (hs 0 j k (Nat.zero_le j) hjk).1

/-- Strict loss at every step. -/
def StrictChain (s : ℕ → ℕ → ℝ) : Prop := ∀ i j k, i ≤ j → j < k → s i k < s i j

/-- Sorting by similarity to the first stage recovers the order of the chain. -/
theorem order_recovered {s : ℕ → ℕ → ℝ} (hs : StrictChain s) : StrictAnti fun j => s 0 j :=
  fun j k hjk => hs 0 j k (Nat.zero_le j) hjk

/-- A stage's place in the chain is read off its similarity to the first stage. -/
theorem later_iff_less_similar {s : ℕ → ℕ → ℝ} (hs : StrictChain s) (j k : ℕ) :
    s 0 k < s 0 j ↔ j < k :=
  (order_recovered hs).lt_iff_lt

/-- No two stages are confused. -/
theorem stage_identified {s : ℕ → ℕ → ℝ} (hs : StrictChain s) {j k : ℕ} (h : s 0 j = s 0 k) :
    j = k :=
  (order_recovered hs).injective h

end IlmTheory
