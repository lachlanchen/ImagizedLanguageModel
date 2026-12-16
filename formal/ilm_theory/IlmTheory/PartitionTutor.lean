import IlmTheory.Information
import Mathlib.Tactic.Ring

/-!
# Teaching a partitioned visual alphabet

The teacher mass on groups is p. The exact term handles all singletons and
one chosen group. The rest has mass a and normalized conditional law r.
The residual draw is an entire student conditional cross-entropy. These
identities apply to arbitrary scalar observations, including individual
derivatives when the sampling law is held fixed. The variance comparator
integrates the root exactly and samples a group and member for the local
term. A single joint surprise can have additional cancellation.
-/

namespace IlmTheory.PartitionTutor

open Finset
variable {I J : Type*} [Fintype I] [Fintype J]

def avg (p f : I → ℝ) : ℝ := ∑ i, p i * f i

def sq (p : I → ℝ) (z : ℝ) (f : I → ℝ) : ℝ := avg p (fun i => (f i - z)^2)

/-- A deterministic part plus the sampled residual. -/
def draw (p r : I → ℝ) (a c : ℝ) (m : I → ℝ) (i : I) : ℝ :=
  c + avg (fun i => p i - a * r i) m + a * m i

theorem affine (r : I → ℝ) (hr : ∑ i, r i = 1) (a b : ℝ) (f : I → ℝ) :
    avg r (fun i => b + a * f i) = b + a * avg r f := by
  unfold avg
  simp only [mul_add, sum_add_distrib, ← sum_mul, hr, one_mul, mul_sum]
  apply congrArg (b + ·)
  exact sum_congr rfl fun _ _ => by ring

/-- All direct rows and the anchor have zero residual sampling weight.
For an empty remainder take a = 0 and any normalized r. -/
theorem unbiased (p r : I → ℝ) (hr : ∑ i, r i = 1) (a c : ℝ) (m : I → ℝ) :
    avg r (draw p r a c m) = c + avg p m := by
  unfold draw
  rw [affine r hr]
  unfold avg
  simp only [sub_mul, sum_sub_distrib, mul_assoc, ← mul_sum]
  ring

/-- Integrate the group cost at the root. Marginalizing the remaining
local term gives the same expectation as observing the complete leaf. -/
theorem two_stage (p r : I → ℝ) (hr : ∑ i, r i = 1) (a : ℝ) (q : I → J → ℝ)
    (hq : ∀ i, ∑ j, q i j = 1) (root : I → ℝ) (leaf : I → J → ℝ) :
    avg r (draw p r a (avg p root) (fun i => avg (q i) (leaf i))) =
    avg p (fun i => avg (q i) (fun j => root i + leaf i j)) := by
  rw [unbiased p r hr]
  unfold avg
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  simp only [mul_add, sum_add_distrib, ← sum_mul, hq, one_mul]

/-- Removing a deterministic group baseline and integrating it exactly
does not alter the target. The group size correction is one choice. -/
theorem centered (p r : I → ℝ) (hr : ∑ i, r i = 1) (a c : ℝ) (m b : I → ℝ) :
    avg r (draw p r a (c + avg p b) (fun i => m i - b i)) = c + avg p m := by
  rw [unbiased p r hr]
  unfold avg
  simp only [mul_sub, sum_sub_distrib]
  ring

theorem shift (p : I → ℝ) (hp : ∑ i, p i = 1) (z : ℝ) (f : I → ℝ) :
    sq p z f = sq p (avg p f) f + (avg p f - z)^2 := by
  let m := avg p f
  have aux : ∑ i, p i * (f i - m) = 0 := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hp, one_mul]
    exact sub_self _
  have form (i : I) :
      p i * (f i - z)^2 =
      p i * (f i - m)^2 + p i * (f i - m) * (2 * (m - z)) + p i * (m - z)^2 := by
    ring
  change (∑ i, p i * (f i - z)^2) = (∑ i, p i * (f i - m)^2) + (m-z)^2
  simp only [form, sum_add_distrib, ← sum_mul, aux, zero_mul, add_zero, hp, one_mul]

theorem mean_sq_le (p : I → ℝ) (hp : ∑ i, p i = 1) (nonneg : ∀ i, 0 ≤ p i)
    (z : ℝ) (f : I → ℝ) : (avg p f - z)^2 ≤ sq p z f := by
  rw [shift p hp]
  exact le_add_of_nonneg_left (sum_nonneg fun i _ => mul_nonneg (nonneg i) (sq_nonneg _))

theorem variance (p r : I → ℝ) (hr : ∑ i, r i = 1) (a c : ℝ) (m : I → ℝ) :
    sq r (c + avg p m) (draw p r a c m) = a^2 * sq r (avg r m) m := by
  have h := unbiased p r hr a c m
  unfold draw at h ⊢
  rw [affine r hr] at h
  have eq : ∀ i, (c + avg (fun k => p k - a * r k) m + a * m i) - (c + avg p m)
      = a * (m i - avg r m) := by
    intro i
    rw [← h]
    ring
  unfold sq avg
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  change r i * ((c + avg (fun k => p k - a * r k) m + a * m i) - (c + avg p m))^2 = a^2 * (r i * (m i - avg r m)^2)
  rw [eq i]
  ring

/-- Averaging inside each sampled group removes within-group noise.
Sampling only the residual further bounds variance by a times that
of sampling the whole local term. -/
theorem variance_le (p r : I → ℝ) (hr : ∑ i, r i = 1) (a c : ℝ)
    (ha : 0 ≤ a) (hn : ∀ i, 0 ≤ r i) (hdom : ∀ i, a * r i ≤ p i)
    (q : I → J → ℝ) (hq : ∀ i, ∑ j, q i j = 1) (hqn : ∀ i j, 0 ≤ q i j)
    (y : I → J → ℝ) :
    let m := fun i => avg (q i) (y i)
    sq r (c + avg p m) (draw p r a c m) ≤ a * avg p (fun i => sq (q i) (avg p m) (y i)) := by
  intro m
  rw [variance p r hr]
  calc
    _ ≤ a^2 * sq r (avg p m) m := by
      apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
      rw [shift r hr (avg p m)]
      exact le_add_of_nonneg_right (sq_nonneg _)
    _ ≤ _ := by
      rw [pow_two, mul_assoc]
      apply mul_le_mul_of_nonneg_left _ ha
      change a * (∑ i, r i * (m i - avg p m)^2) ≤ ∑ i, p i * sq (q i) (avg p m) (y i)
      rw [mul_sum]
      apply sum_le_sum
      intro i _
      rw [← mul_assoc]
      exact mul_le_mul (hdom i) (mean_sq_le (q i) (hq i) (hqn i) (avg p m) (y i))
        (sq_nonneg _) ((mul_nonneg ha (hn i)).trans (hdom i))

end IlmTheory.PartitionTutor
