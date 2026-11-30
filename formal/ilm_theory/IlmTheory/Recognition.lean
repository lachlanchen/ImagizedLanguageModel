import IlmTheory.Sufficiency

/-!
# Canonicalise, then count: what a recogniser's errors cost (E12e, E17)

A two-part reader first maps each cell to a canonical sign and then predicts
with a language memory over canonical signs. Its loss with an imperfect
recogniser is controlled by two numbers.

* `floor_loss_le` : a predictor that never gives the target less than `f > 0`
  has loss at most `-log f`. A mixture with a uniform floor has such an `f`.
* `recognition_degradation` : if the recognised history equals the true one on a
  set of cases of probability at least `1 - δ`, and the loss never exceeds
  `Lmax`, then the expected loss rises by at most `δ * Lmax`.
* `canonical_reader_bound` : together, reading through a recogniser costs at
  most `δ * (-log f)` more than reading the true signs.

So a modern language memory reads another form of the script as well as its
recogniser allows, and degrades gracefully, not catastrophically.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

/-- A floor on the target's probability caps the loss. -/
theorem floor_loss_le (q f : ℝ) (hf : 0 < f) (hq : f ≤ q) : -Real.log q ≤ -Real.log f := by
  have := Real.log_le_log hf hq
  linarith

/-- **Graceful degradation.** `ℓ` is the loss with the true history, `ℓ'` with the
recognised one; they agree on `G`, whose complement has probability at most `δ`. -/
theorem recognition_degradation {ι : Type*} [Fintype ι] [DecidableEq ι] (p ℓ ℓ' : ι → ℝ)
    (G : Finset ι) (Lmax δ : ℝ) (hp : ∀ i, 0 ≤ p i) (hℓ : ∀ i, 0 ≤ ℓ i)
    (hsame : ∀ i ∈ G, ℓ' i = ℓ i) (hmax : ∀ i, ℓ' i ≤ Lmax) (hL : 0 ≤ Lmax)
    (hbad : ∑ i ∈ Gᶜ, p i ≤ δ) :
    ∑ i, p i * ℓ' i ≤ ∑ i, p i * ℓ i + δ * Lmax := by
  have split : ∀ f : ι → ℝ, ∑ i, f i = ∑ i ∈ G, f i + ∑ i ∈ Gᶜ, f i := fun f =>
    (Finset.sum_add_sum_compl G f).symm
  rw [split fun i => p i * ℓ' i, split fun i => p i * ℓ i]
  have hG : ∑ i ∈ G, p i * ℓ' i = ∑ i ∈ G, p i * ℓ i :=
    Finset.sum_congr rfl fun i hi => by rw [hsame i hi]
  have hbad' : ∑ i ∈ Gᶜ, p i * ℓ' i ≤ δ * Lmax := by
    calc ∑ i ∈ Gᶜ, p i * ℓ' i ≤ ∑ i ∈ Gᶜ, p i * Lmax :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hmax i) (hp i)
      _ = (∑ i ∈ Gᶜ, p i) * Lmax := by rw [Finset.sum_mul]
      _ ≤ δ * Lmax := mul_le_mul_of_nonneg_right hbad hL
  have hrest : 0 ≤ ∑ i ∈ Gᶜ, p i * ℓ i :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hp i) (hℓ i)
  linarith

/-- **Reading through a recogniser.** With a probability floor `f ≤ 1` on every
target, the recognised reader loses at most `δ * (-log f)` more than the true one. -/
theorem canonical_reader_bound {ι : Type*} [Fintype ι] [DecidableEq ι] (p q q' : ι → ℝ)
    (G : Finset ι) (f δ : ℝ) (hp : ∀ i, 0 ≤ p i) (hf : 0 < f) (hf1 : f ≤ 1)
    (hq1 : ∀ i, q i ≤ 1) (hq : ∀ i, f ≤ q i) (hq' : ∀ i, f ≤ q' i)
    (hsame : ∀ i ∈ G, q' i = q i) (hbad : ∑ i ∈ Gᶜ, p i ≤ δ) :
    ∑ i, p i * (-Real.log (q' i)) ≤ ∑ i, p i * (-Real.log (q i)) + δ * (-Real.log f) := by
  have hL : 0 ≤ -Real.log f := by
    have := Real.log_nonpos hf.le hf1
    linarith
  have hℓ : ∀ i, 0 ≤ -Real.log (q i) := fun i => by
    have := Real.log_nonpos (hf.trans_le (hq i)).le (hq1 i)
    linarith
  have hsame' : ∀ i ∈ G, -Real.log (q' i) = -Real.log (q i) := fun i hi => by rw [hsame i hi]
  exact recognition_degradation p (fun i => -Real.log (q i)) (fun i => -Real.log (q' i)) G
    (-Real.log f) δ hp hℓ hsame' (fun i => floor_loss_le _ _ hf (hq' i)) hL hbad

end IlmTheory
