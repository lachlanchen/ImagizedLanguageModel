import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Finite upper bounds for appending to an unfinished translation

Fix one window order. For a type, a occurrences are already visible, g are
new and t belong to the reference. Among the g new occurrences, b are
known to straddle the join with a prefix absent from the residual reference.
The string-to-count step and the choice of the numerical horizon are checked
by the two implementations separately. All inequalities here are exact.
-/
open scoped BigOperators
namespace IlmTheory.CompletionBound

variable {α : Type*}

/-- A crossing that starts with the fixed fragment cannot be a residual hit. -/
theorem no_remaining_match (starts : α → Prop) (a t : α → ℕ)
    (h : ∀ x, a x < t x → ¬ starts x) {x : α} (hx : starts x) :
    t x ≤ a x := le_of_not_gt (fun he => h x he hx)

/-- The irretrievable occurrences are disjoint from all credited occurrences. -/
theorem lost_per_type (a g t b : ℕ) (hb : b ≤ g) (h : 0 < b → t ≤ a) :
    min (a + g) t + (a - t) + b ≤ a + g := by
  by_cases hz : b = 0
  · omega
  · have := h (Nat.pos_of_ne_zero hz)
    omega

/-- One denominator counts output windows. All counts include repeats. -/
theorem clipped_output (s : Finset α) (a g t b : α → ℕ)
    (hb : ∀ x ∈ s, b x ≤ g x) (h : ∀ x ∈ s, 0 < b x → t x ≤ a x) :
    (∑ x ∈ s, min (a x + g x) (t x)) + (∑ x ∈ s, (a x - t x)) +
        (∑ x ∈ s, b x) ≤ ∑ x ∈ s, (a x + g x) := by
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum (fun x hx => lost_per_type _ _ _ _ (hb x hx) (h x hx))

theorem clipped_reference (s : Finset α) (a g t : α → ℕ) :
    (∑ x ∈ s, min (a x + g x) (t x)) ≤ ∑ x ∈ s, t x :=
  Finset.sum_le_sum (fun _ _ => min_le_right _ _)

/-- The registered character F score at one order, with recall weight four. -/
noncomputable def quality (m u t : ℝ) := 5 * m / (u + 4 * t)

/-- This bound uses the prefix excess alone. -/
theorem loose_upper {m u t e : ℝ} (ht : 0 < t) (hu : 0 ≤ u)
    (he : 0 ≤ e) (hm : m ≤ t) (hl : m + e ≤ u) :
    quality m u t ≤ 5 * t / (5 * t + e) := by
  unfold quality
  apply (div_le_div_iff (by positivity) (by positivity)).2
  nlinarith [mul_nonneg (sub_nonneg.mpr hm) (show 0 ≤ 4 * t + e by positivity),
    mul_le_mul_of_nonneg_left hl ht.le]

noncomputable def envelope (u t e : ℝ) := quality (min t (u - e)) u t

theorem at_length {m u t e : ℝ} (ht : 0 < t) (hu : 0 ≤ u)
    (hm : m ≤ t) (hl : m + e ≤ u) :
    quality m u t ≤ envelope u t e := by
  exact div_le_div_of_nonneg_right
    (mul_le_mul_of_nonneg_left (le_min hm (le_sub_iff_add_le.mpr hl)) (by norm_num))
    (by positivity)

/-- At or beyond a common horizon, every order has exhausted its possible
    numerator. A later length can only lower its upper bound. -/
theorem past_horizon {t u v e f : ℝ} (ht : 0 < t) (hu : 0 ≤ u)
    (hs : t + e ≤ u) (hv : u ≤ v) (hf : e = f) :
    envelope v t f ≤ envelope u t e := by
  subst f
  have h : t ≤ u - e := le_sub_iff_add_le.mpr hs
  have h' : t ≤ v - e := le_sub_iff_add_le.mpr (hs.trans hv)
  unfold envelope quality
  rw [min_eq_left h, min_eq_left h']
  exact div_le_div_of_nonneg_left (by positivity) (by positivity)
    (add_le_add_right hv _)

/-- A single length works simultaneously for all orders. The right side
    uses only lengths ≤ H, even when the completion is arbitrarily long. -/
theorem finite_search (orders : Finset α) (u e : α → ℕ → ℝ)
    (t m : α → ℝ) (H n : ℕ)
    (ht : ∀ k ∈ orders, 0 < t k)
    (hu : ∀ k ∈ orders, ∀ j, 0 ≤ u k j)
    (hm : ∀ k ∈ orders, m k ≤ t k)
    (hl : ∀ k ∈ orders, m k + e k n ≤ u k n)
    (hs : ∀ k ∈ orders, t k + e k H ≤ u k H)
    (hv : ∀ k ∈ orders, H ≤ n → u k H ≤ u k n)
    (hf : ∀ k ∈ orders, H ≤ n → e k H = e k n) :
    (∑ k ∈ orders, quality (m k) (u k n) (t k)) ≤
    ∑ k ∈ orders, envelope (u k (min n H)) (t k) (e k (min n H)) := by
  refine Finset.sum_le_sum fun k hk => ?_
  refine (at_length (ht k hk) (hu k hk n) (hm k hk) (hl k hk)).trans ?_
  rcases le_total n H with h | h
  · rw [min_eq_left h]
  · rw [min_eq_right h]
    exact past_horizon (ht k hk) (hu k hk H) (hs k hk) (hv k hk h) (hf k hk h)

end IlmTheory.CompletionBound
