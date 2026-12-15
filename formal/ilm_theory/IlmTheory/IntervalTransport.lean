import IlmTheory.Information
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! # Comparing a reader's intervals across two tapes

The teacher sees the original cells. Its legal spans form a finite type I.
Inject each old endpoint into the expanded tape. On the images of these spans
the student law is q. It can sum to less than one since the student is also
allowed to select newly inserted endpoints. The results use natural logarithms
and the KL term *before* the temperature-squared multiplier.
-/

namespace IlmTheory.IntervalTransport

open Finset Real
variable {I J : Type*} [Fintype I]

omit [Fintype I] in
/-- Two distinct pairs of endpoints cannot share a lift. -/
theorem endpoints (f : I → J) (hf : Function.Injective f) :
    Function.Injective (fun p : I × I => (f p.1, f p.2)) := by
  intro u v e
  exact Prod.ext (hf (congrArg Prod.fst e)) (hf (congrArg Prod.snd e))

/-- The widened branch accepts at most 80 original cells and adds at most
eight. No originally legal inclusive span can exceed the width limit. -/
theorem inclusive_limit {a b n : ℕ} (f : ℕ → ℕ) (hn : n ≤ 80) (hb : b < n)
    (hf : f b ≤ b + 8) : f b + 1 - f a ≤ 96 := by
  omega

/-- Even if teacher and conditional student agree, conditioning the
student law inside the old support drops the entire escape penalty. -/
theorem split (p q : I → ℝ) (s : ℝ) (hp : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1)
    (h : ∀ i, 0 < p i → 0 < q i) (hs : 0 < s) :
    kl p q = kl p (fun i => q i / s) - Real.log s := by
  have term : ∀ i, p i * Real.log (p i / (q i / s)) =
      p i * Real.log (p i / q i) + p i * Real.log s := by
    intro i
    rcases (hp i).eq_or_lt with e | e
    · simp [← e]
    rw [div_div_eq_mul_div, mul_div_right_comm, Real.log_mul
      (div_pos e (h i e)).ne' hs.ne', mul_add]
  unfold kl
  simp_rw [term]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, hp1]
  ring

theorem escape (p q : I → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i, p i = 1) (h : ∀ i, 0 < p i → 0 < q i)
    (hs : 0 < ∑ i, q i) : -Real.log (∑ i, q i) ≤ kl p q := by
  have norm : ∑ i, q i / (∑ j, q j) ≤ 1 := by
    rw [← Finset.sum_div, div_self hs.ne']
  have g := gibbs p (fun i => q i / ∑ j, q j)
    hp (fun i => div_nonneg (hq i) hs.le) (fun i hi => div_pos (h i hi) hs) hp1 norm
  rw [split p q _ hp hp1 h hs]
  linarith

/-- This log-loss bound holds cell by cell, even with zero teacher mass. -/
theorem root_term {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (h : 0 < x → 0 < y) :
    (√x - √y)^2 + (x-y) ≤ x * Real.log (x/y) := by
  rcases hx.eq_or_lt with e | e
  · subst x
    simp [Real.sq_sqrt hy]
  have a := Real.sqrt_pos.2 e
  have b := Real.sqrt_pos.2 (h e)
  have d := gibbs_term hx (mul_pos a b).le (fun _ => mul_pos a b)
  rw [Real.log_div e.ne' (mul_pos a b).ne', Real.log_mul a.ne' b.ne',
      Real.log_sqrt hx, Real.log_sqrt hy] at d
  rw [Real.log_div e.ne' (h e).ne']
  nlinarith [Real.sq_sqrt hx, Real.sq_sqrt hy]

/-- The unnormalized loss pays for every displaced square root *and*
the entire probability of endpoints outside the image of the injection. -/
theorem root_cost (p q : I → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i, p i = 1) (h : ∀ i, 0 < p i → 0 < q i) :
    (∑ i, (√(p i) - √(q i))^2) + (1 - ∑ i, q i) ≤ kl p q := by
  have d := Finset.sum_le_sum (s := Finset.univ) (fun i _ => root_term (hp i) (hq i) (h i))
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, hp1] at d
  exact d

private lemma reversal {u v a b : ℝ} (hu : v ≤ u) (hab : a ≤ b) :
    (u-v)^2 ≤ 2*((u-a)^2+(v-b)^2) := by
  nlinarith [sq_nonneg ((u-a)+(v-b)), sq_nonneg (b-a),
     mul_nonneg (sub_nonneg.mpr hu) (sub_nonneg.mpr hab)]

/-- A strict certificate against a different old endpoint pair. -/
theorem inside (p q : I → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i, p i = 1) (h : ∀ i, 0 < p i → 0 < q i) (hs : ∑ i, q i ≤ 1)
    (i j : I) (hne : i ≠ j) (order : p j ≤ p i)
    (margin : 2 * kl p q < (√(p i) - √(p j))^2) :
    q j < q i := by
  classical
  by_contra! e
  have d := reversal (Real.sqrt_le_sqrt order) (Real.sqrt_le_sqrt e)
  have c := root_cost p q hp hq hp1 h
  have small : ∑ k ∈ ({i,j} : Finset I), (√(p k) - √(q k))^2 ≤
      ∑ k, (√(p k) - √(q k))^2 :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => sq_nonneg _
  rw [Finset.sum_pair hne] at small
  linarith

/-- A strict certificate against any candidate that uses a new endpoint.
The mass bound also permits testing the entire competing event at once. -/
theorem outside (p q : I → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i, p i = 1) (h : ∀ i, 0 < p i → 0 < q i)
    (i : I) {r : ℝ} (h0 : 0 ≤ r) (hr : r ≤ 1 - ∑ i, q i)
    (margin : 2 * kl p q < p i) : r < q i := by
  by_contra! e
  have d := reversal (Real.sqrt_nonneg (p i)) (Real.sqrt_le_sqrt e)
  rw [sub_zero, zero_sub, neg_sq, Real.sq_sqrt (hp i), Real.sq_sqrt h0] at d
  have c := root_cost p q hp hq hp1 h
  have small : (√(p i) - √(q i))^2 ≤ ∑ k, (√(p k) - √(q k))^2 :=
    Finset.single_le_sum (f := fun k => (√(p k) - √(q k))^2)
      (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
  linarith

/-- One inequality handles the entire lifted vocabulary and every extension.
The runner-up cap b can be zero if the old alphabet has one member. -/
theorem protected_leader (p q : I → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i, p i = 1) (h : ∀ i, 0 < p i → 0 < q i) (hs : ∑ i, q i ≤ 1)
    (i : I) {b : ℝ} (hb : b ≤ p i) (hr : ∀ j, i ≠ j → p j ≤ b)
    (margin : 2 * kl p q < (√(p i) - √b)^2) :
    (∀ j, i ≠ j → q j < q i) ∧ 1 - (∑ j, q j) < q i := by
  have hi := Real.sqrt_le_sqrt hb
  constructor
  · intro j ne
    have lt := Real.sqrt_le_sqrt (hr j ne)
    apply inside p q hp hq hp1 h hs i j ne ((hr j ne).trans hb)
    exact margin.trans_le (pow_le_pow_left (sub_nonneg.mpr hi)
      (sub_le_sub_left lt _) 2)
  · apply outside p q hp hq hp1 h i (sub_nonneg.mpr hs) le_rfl
    refine margin.trans_le ?_
    exact (pow_le_pow_left (sub_nonneg.mpr hi)
      (sub_le_self _ (Real.sqrt_nonneg b)) 2).trans (Real.sq_sqrt (hp i)).le

/-- When the original support consists of a single interval, its conditional
law has loss zero for every positive retained mass, even if it loses. -/
theorem conditional_counterexample (s : ℝ) (hs : 0 < s) (hl : s < 1/2) :
    kl (fun _ : Unit => (1:ℝ)) (fun _ => s/s) = 0 ∧ s < 1-s := by
  constructor
  · simp [kl, div_self hs.ne']
  · linarith

end IlmTheory.IntervalTransport
