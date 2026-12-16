import IlmTheory.Information
import Mathlib.Data.Fintype.Pi
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# Drawing a subset of the visual dictionary

For one fixed visual input, p is the conditional target distribution and q
is a proposal of full support. A candidate list has labelled *positions*.
Its entries can repeat. Only the common true position has density p.
All other draws have density q. No independence across input locations
in a minibatch is required for this argument at one location.
-/

set_option linter.unusedSectionVars false

namespace IlmTheory.VisualCandidates
open Finset

variable {I A : Type*} [Fintype I] [Nonempty I] [DecidableEq I]

noncomputable def z (s q : A → ℝ) (x : I → A) : ℝ :=
  ∑ j, s (x j) / q (x j)

noncomputable def law (s q : A → ℝ) (x : I → A) (i : I) : ℝ :=
  (s (x i) / q (x i)) / z s q x

noncomputable def joint (p q : A → ℝ) (x : I → A) (i : I) : ℝ :=
  p (x i) * ∏ j ∈ univ.erase i, q (x j)

variable {p q s : A → ℝ}

private lemma z_pos (hs : ∀ a, 0 < s a) (hq : ∀ a, 0 < q a) (x : I → A) :
    0 < z s q x :=
  sum_pos (fun i _ => div_pos (hs (x i)) (hq (x i))) univ_nonempty

private lemma law_pos (hs : ∀ a, 0 < s a) (hq : ∀ a, 0 < q a) (x : I → A) (i : I) :
    0 < law s q x i :=
  div_pos (div_pos (hs _) (hq _)) (z_pos hs hq x)

private lemma unit (hs : ∀ a, 0 < s a) (hq : ∀ a, 0 < q a) (x : I → A) :
    ∑ i, law s q x i = 1 := by
  simp only [law, ← sum_div]
  exact div_self (z_pos hs hq x).ne'

private lemma factor (p : A → ℝ) (hq : ∀ a, 0 < q a) (x : I → A) (i : I) :
    joint p q x i = p (x i) / q (x i) * ∏ j, q (x j) := by
  rw [← mul_prod_erase univ (fun j => q (x j)) (mem_univ i)]
  unfold joint
  rw [← mul_assoc, div_mul_cancel₀ _ (hq _).ne']

private lemma positive (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a) (x : I → A) :
    0 < ∑ i, joint p q x i :=
  sum_pos (fun i _ => mul_pos (hp (x i)) (prod_pos (fun j _ => hq (x j)))) univ_nonempty

/-- Conditional probability that a given slot is the true one after uniform insertion. -/
theorem conditional (p : A → ℝ) (hq : ∀ a, 0 < q a) (x : I → A) (i : I) :
    joint p q x i / (∑ j, joint p q x j) = law p q x i := by
  simp only [factor p hq, ← sum_mul]
  have h : 0 < ∏ j, q (x j) := prod_pos fun _ _ => hq _
  exact mul_div_mul_right _ _ h.ne'

/-- Duplicates remain competing positions, including collisions with the true class. -/
theorem same_class (s q : A → ℝ) (x : I → A) (i j : I) (h : x i = x j) :
    law s q x i = law s q x j := by simp [law, h]

/-- The actual log-proposal subtraction gives this posterior for positive raw weights. -/
theorem softmax_form (hs : ∀ a, 0 < s a) (hq : ∀ a, 0 < q a) (x : I → A) (i : I) :
    Real.exp (Real.log (s (x i)) - Real.log (q (x i))) /
      (∑ j, Real.exp (Real.log (s (x j)) - Real.log (q (x j)))) = law s q x i := by
  simp only [Real.exp_sub, Real.exp_log (hs _), Real.exp_log (hq _), law, z]

variable [Fintype A]

/-- Expected loss with the positive example placed at a fixed index. -/
noncomputable def draw (p q s : A → ℝ) (i : I) : ℝ :=
  ∑ x : I → A, joint p q x i * (-Real.log (law s q x i))

private def permute (e : Equiv.Perm I) : Equiv.Perm (I → A) where
  toFun x := x ∘ e
  invFun x := x ∘ e.symm
  left_inv x := by ext j; simp
  right_inv x := by ext j; simp

/-- Always putting the positive at position zero gives the same expected loss. -/
theorem draw_symmetric (p s : A → ℝ) (hq : ∀ a, 0 < q a) (i k : I) :
    draw p q s i = draw p q s k := by
  classical
  let e := Equiv.swap i k
  unfold draw
  rw [← Equiv.sum_comp (permute e) (fun x : I → A => joint p q x i * (-Real.log (law s q x i)))]
  refine sum_congr rfl fun x _ => ?_
  have hi : e i = k := Equiv.swap_apply_left i k
  have hz : z s q (permute e x) = z s q x :=
    Equiv.sum_comp e (fun j => s (x j) / q (x j))
  have hprod : (∏ j, q (permute e x j)) = ∏ j, q (x j) :=
    Equiv.prod_comp e (fun j => q (x j))
  have hxi : permute e x i = x k := congrArg x hi
  rw [factor p hq, factor p hq, hprod, law, law, hz, hxi]

/-- Averaging uniform insertion reduces to a positive mixture of conditional log-losses. -/
theorem all_draws (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a) (s : A → ℝ) (i : I) :
    (Fintype.card I : ℝ) * draw p q s i =
      ∑ x : I → A, (∑ j, joint p q x j) * crossEntropy (law p q x) (law s q x) := by
  classical
  have hc : (∑ j : I, draw p q s j) = (Fintype.card I : ℝ) * draw p q s i := by
    simp_rw [fun j : I => draw_symmetric p s hq j i]
    simp
  rw [← hc]
  unfold draw
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  unfold crossEntropy
  rw [mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [← mul_assoc, ← conditional p hq, mul_div_cancel₀ _ (positive hp hq x).ne']

private lemma difference (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hs : ∀ a, 0 < s a) (x : I → A) :
    entropy (law p q x) ≤ crossEntropy (law p q x) (law s q x) :=
  crossEntropy_ge_entropy _ _ (fun j => (law_pos hp hq x j).le)
    (fun j => (law_pos hs hq x j).le) (fun j _ => law_pos hs hq x j)
    (unit hp hq x) (unit hs hq x).le

/-- For every positive scoring function, the true law is a population minimizer. -/
theorem sampled_optimal (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hs : ∀ a, 0 < s a) (i : I) : draw p q p i ≤ draw p q s i := by
  apply le_of_mul_le_mul_left _ (Nat.cast_pos.mpr (Fintype.card_pos (α := I)) : (0:ℝ) < _)
  rw [all_draws hp hq, all_draws hp hq]
  exact sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (difference hp hq hs x) (positive hp hq x).le

private lemma at_optimum (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hs : ∀ a, 0 < s a) (i : I) (h : draw p q s i = draw p q p i) :
    ∀ (x : I → A) (j : I), law s q x j = law p q x j := by
  classical
  intro x j
  by_contra hne
  have hlt : (Fintype.card I : ℝ) * draw p q p i < (Fintype.card I : ℝ) * draw p q s i := by
    rw [all_draws hp hq, all_draws hp hq]
    refine sum_lt_sum (fun y _ => mul_le_mul_of_nonneg_left (difference hp hq hs y) (positive hp hq y).le)
      ⟨x, mem_univ _, mul_lt_mul_of_pos_left ?_ (positive hp hq x)⟩
    have hkl := gibbs_strict (law p q x) (law s q x) (fun t => (law_pos hp hq x t).le)
      (fun t => (law_pos hs hq x t).le) (fun t _ => law_pos hs hq x t)
      (unit hp hq x) (unit hs hq x).le j (law_pos hp hq x j) hne
    rw [crossEntropy_eq _ (law s q x) (fun t _ => law_pos hs hq x t)
      (fun t => (law_pos hp hq x t).le)]
    exact lt_add_of_pos_right _ hkl
  rw [h] at hlt
  exact (lt_irrefl _) hlt

/-- Equality recovers the target ratios on *all* pairs, even for two sampled positions. -/
theorem sampled_identifies [Nontrivial I] (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hs : ∀ a, 0 < s a) (i : I) (h : draw p q s i = draw p q p i) (a b : A) :
    s a / s b = p a / p b := by
  obtain ⟨j, hj⟩ := exists_ne i
  let x : I → A := fun k => if k = i then a else b
  have f (v : A → ℝ) (hv : ∀ k, 0 < v k) :
      law v q x i / law v q x j * (q a / q b) = v a / v b := by
    have hi : x i = a := if_pos rfl
    have hk : x j = b := if_neg hj
    rw [law, law, hi, hk]
    field_simp [(hv a).ne', (hv b).ne', (hq a).ne', (hq b).ne', (z_pos hv hq x).ne']
    ac_rfl
  rw [← f s hs, ← f p hp, at_optimum hp hq hs i h x i, at_optimum hp hq hs i h x j]

/-- Using raw scores in the subset objective would instead identify density ratios. -/
theorem uncorrected_reweights (hq : ∀ a, 0 < q a) (s : A → ℝ) (x : I → A) (i : I) :
    law (fun a => s a * q a) q x i = s (x i) / ∑ j, s (x j) := by
  simp only [law, z, mul_div_cancel_right₀ _ (hq _).ne']

/-- A bounded spherical readout can still be misspecified. This isolates an obstruction
that neither the number of negatives nor the exact optimizer removes. -/
theorem bounded_cosine (u : A → ℝ) (a b : A) (scale : ℝ)
    (h : |u a - u b| ≤ 2) (hscale : 0 ≤ scale) :
    Real.exp (scale * u a) / Real.exp (scale * u b) ≤ Real.exp (2 * scale) := by
  rw [← Real.exp_sub, Real.exp_le_exp, ← mul_sub, mul_comm 2]
  exact mul_le_mul_of_nonneg_left (le_trans (le_abs_self _) h) hscale

end IlmTheory.VisualCandidates
