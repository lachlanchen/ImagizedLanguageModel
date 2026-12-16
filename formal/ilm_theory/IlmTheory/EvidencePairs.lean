import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith

/-!
# Choosing a pair of pictured documents

The score of an unordered pair is the average of the same function on
the two directions. A record contains the two individual visual summaries
and the directed measurements, or zeros in the latter block. The results
apply to arbitrary encoders and comparators of these records.
-/

namespace IlmTheory.EvidencePairs
open Finset

variable {ι X : Type*}

def indistinguishable (view : ι → X × X) (a b : ι) :=
  view a = view b ∨ view a = (view b).swap

noncomputable def score (view : ι → X × X) (f : X → ℝ) (a : ι) :=
  (f (view a).1 + f (view a).2) / 2

theorem same_score {view : ι → X × X} (f : X → ℝ) {a b : ι}
    (h : indistinguishable view a b) : score view f a = score view f b := by
  unfold score
  rcases h with h | h
  · rw [h]
  · rw [h]
    simp [add_comm]

theorem no_strict_choice {view : ι → X × X} (f : X → ℝ) {a b : ι}
    (h : indistinguishable view a b) (different : a ≠ b) :
    ¬ (∀ c, a ≠ c → score view f c < score view f a) := by
  intro win
  exact (ne_of_lt (win b different)) (same_score f h).symm

/-- A class of indistinguishable candidates is a sub-event in the softmax. -/
theorem orbit_mass (view : ι → X × X) (f : X → ℝ) (response : ℝ → ℝ)
    (a : ι) (s : Finset ι) (same : ∀ b ∈ s, indistinguishable view b a)
    (mass : ∑ b ∈ s, response (score view f b) ≤ 1) :
    (s.card : ℝ) * response (score view f a) ≤ 1 := by
  calc
    _ = ∑ _b ∈ s, response (score view f a) := by simp
    _ = ∑ b ∈ s, response (score view f b) := by
      refine sum_congr rfl ?_
      intro b hb
      rw [same_score f (same b hb)]
    _ ≤ _ := mass

/-- Log loss for the correct pair alone. The single request suffices. -/
theorem log_loss_floor {p k : ℝ} (hp : 0 < p) (hk : 0 < k) (h : k * p ≤ 1) :
    Real.log k ≤ -Real.log p := by
  have b := Real.log_le_log (mul_pos hk hp) h
  rw [Real.log_one, Real.log_mul hk.ne' hp.ne'] at b
  linarith

/-- If the missing evidence can point to any one of n distinct documents,
all with identical input to the selector, mixing selections does not evade
the bound. Sum the probability awarded to each of the different targets. -/
theorem candidates_bound {Y : Type*} (n : Finset ι) (observe : ι → X)
    (target : ι → Y) (choose : X → Y → ℝ) (x : X)
    (same : ∀ i ∈ n, observe i = x)
    (distinct : Set.InjOn target n)
    [DecidableEq Y] (mass : ∑ y ∈ n.image target, choose x y ≤ 1) :
    ∑ i ∈ n, choose (observe i) (target i) ≤ 1 := by
  rw [sum_image distinct] at mass
  refine le_trans (le_of_eq (sum_congr rfl ?_)) mass
  intro i hi
  rw [same i hi]

/-- GeLU's normal CDF has the indicated symmetry. A pair of hidden
channels therefore transports a signed value exactly in real arithmetic. -/
theorem split_gelu (cdf : ℝ → ℝ) (sym : ∀ u, cdf u + cdf (-u) = 1) (x : ℝ) :
    x * cdf x - (-x) * cdf (-x) = x := by
  rw [neg_mul, sub_neg_eq_add, ← mul_add, sym x, mul_one]

noncomputable def directed (a b e : ℝ) := 2 * (a + b + e)

noncomputable def route (a b e f : ℝ) := (directed a b e + directed b a f) / 2

theorem relation_score (a b e f : ℝ) :
    route a b e f = 2 * (a + b) + e + f := by
  unfold route directed
  ring

/-- On the single-mark cycle, a query names exactly one title. The outgoing
bridge is marked once, the return to the named title is not marked.
Non-incident pairs have no title match and at most two directed hits. -/
theorem hidden_successor {a b e f : ℝ}
    (rival : (a + b = 1 ∧ e + f = 0) ∨ (a + b = 0 ∧ e + f ≤ 2)) :
    route a b e f + 1 ≤ route 1 0 0 1 := by
  rw [relation_score, relation_score]
  rcases rival with ⟨u,v⟩ | ⟨u,v⟩ <;> linarith

/-- Six units of possible error per score. The certificate is strict even
if errors affect both pairs adversarially within the stated budget. -/
theorem perturbed_winner (A B C D a b c d : ℝ) {ε : ℝ} (radius : 12 * ε < 1)
    (ha : -ε ≤ a - A) (hb : -ε ≤ b - B) (hc : -ε ≤ c - C) (hd : -ε ≤ d - D)
    (W X Y Z w x y z : ℝ)
    (hw : w - W ≤ ε) (hx : x - X ≤ ε) (hy : y - Y ≤ ε) (hz : z - Z ≤ ε)
    (margin : route W X Y Z + 1 ≤ route A B C D) :
    route w x y z < route a b c d := by
  rw [relation_score, relation_score] at margin ⊢
  linarith

end IlmTheory.EvidencePairs
