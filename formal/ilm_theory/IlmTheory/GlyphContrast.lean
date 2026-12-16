import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel

/-!
# Which contextual differences can survive a glyph bottleneck?

Each finite set contains occurrences in one field of one request with
the same observed image. The teacher and predictor may use arbitrary
coordinates, including post-quantization vectors. They must be in the
same inner-product space. The loss in the experiment sums over groups,
then divides by a common occurrence and coordinate count.
-/

namespace IlmTheory.GlyphContrast
open scoped RealInnerProductSpace
open Finset

variable {I E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def avg (s : Finset I) (x : I → E) : E :=
  (s.card : ℝ)⁻¹ • ∑ i ∈ s, x i

noncomputable def dev (s : Finset I) (x : I → E) (i : I) : E :=
  x i - avg s x

noncomputable def energy (s : Finset I) (x : I → E) : ℝ :=
  ∑ i ∈ s, ‖x i‖^2

noncomputable def loss (s : Finset I) (y x : I → E) : ℝ :=
  energy s (fun i => dev s y i - dev s x i)

theorem balance (s : Finset I) (x : I → E) :
    ∑ i ∈ s, dev s x i = 0 := by
  by_cases hs : s = ∅
  · simp [hs]
  have hn : (s.card : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr (Finset.nonempty_iff_ne_empty.mpr hs))
  rw [show (∑ i ∈ s, dev s x i) = ∑ i ∈ s, (x i - avg s x) from rfl,
      sum_sub_distrib, sum_const, ← Nat.cast_smul_eq_nsmul ℝ, avg, smul_smul, mul_inv_cancel₀ hn,
      one_smul, sub_self]

private theorem adjust (s : Finset I) (hs : s.Nonempty) (x : I → E) (a : E) :
    dev s (fun i => x i + a) = dev s x := by
  have hn : (s.card : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr hs)
  funext i
  simp only [dev, avg, sum_add_distrib, sum_const, ← Nat.cast_smul_eq_nsmul ℝ, smul_add,
    smul_smul, inv_mul_cancel₀ hn, one_smul, add_sub_add_right_eq_sub]

/-- Arbitrary additive information shared within the image class is invisible. -/
theorem translation (s : Finset I) (y x : I → E) (a b : E) :
    loss s (fun i => y i + a) (fun i => x i + b) = loss s y x := by
  rcases s.eq_empty_or_nonempty with h|h
  · simp [h, loss, energy]
  simp only [loss, adjust s h]

private theorem spread (s : Finset I) (z : I → E) (hz : ∑ i ∈ s, z i = 0) :
    (∑ i ∈ s, ∑ j ∈ s, ‖z i - z j‖^2) = 2 * s.card * energy s z := by
  simp only [energy, norm_sub_sq_real, sum_sub_distrib, sum_add_distrib, ← mul_sum,
    ← inner_sum, hz, inner_zero_right, mul_zero, sub_zero, sum_const, nsmul_eq_mul]
  ring

/-- Complete ordered pairs, including zero diagonals. No quadratic tensor is needed. -/
theorem pairwise (s : Finset I) (y x : I → E) :
    (∑ i ∈ s, ∑ j ∈ s, ‖(y i - y j) - (x i - x j)‖^2) =
      2 * s.card * loss s y x := by
  have hz : ∑ i ∈ s, (dev s y i - dev s x i) = 0 := by
    rw [sum_sub_distrib, balance, balance, sub_self]
  unfold loss
  rw [← spread _ _ hz]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  congr 2
  simp only [dev]
  abel

/-- The exact price of any other choice of correction per repeated mark. -/
theorem profile (s : Finset I) (y x : I → E) (a : E) :
    (∑ i ∈ s, ‖y i - x i - a‖^2) =
      loss s y x + s.card * ‖a - (avg s y - avg s x)‖^2 := by
  have hz : ∑ i ∈ s, (dev s y i - dev s x i) = 0 := by
    rw [sum_sub_distrib, balance, balance, sub_self]
  have hid (i : I) : y i - x i - a =
      (dev s y i - dev s x i) - (a - (avg s y - avg s x)) := by
    unfold dev
    abel
  simp_rw [hid, norm_sub_sq_real (dev s y _ - dev s x _) (a - _)]
  simp only [loss, energy, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_inner,
    hz, inner_zero_left, mul_zero, sub_zero, sum_const, nsmul_eq_mul]

/-- All image-only predictions incur the same cost, regardless of complexity. -/
theorem shape_only (s : Finset I) (x : I → E) (a : E) :
    loss s (fun _ => a) x = energy s (dev s x) := by
  have h := translation s (fun _ => (0 : E)) x a 0
  simp only [zero_add, add_zero] at h
  rw [h]
  simp only [loss, energy, dev, avg, sum_const_zero, smul_zero, sub_zero, zero_sub, norm_neg]

/-- A useful prediction must covary with the teacher strongly enough to
pay for its own energy. Nonzero variation alone does not suffice. -/
theorem gain (s : Finset I) (y x : I → E) :
    energy s (dev s x) - loss s y x =
      2 * (∑ i ∈ s, ⟪dev s y i, dev s x i⟫) - energy s (dev s y) := by
  simp only [loss, energy, norm_sub_sq_real, sum_add_distrib, sum_sub_distrib, ← mul_sum]
  ring

/-- When the alternate target has the same centered energy (e.g. a
permutation), only the difference in alignment contributes to the gap. -/
theorem rematched (s : Finset I) (y x x' : I → E)
    (hx : energy s (dev s x') = energy s (dev s x)) :
    loss s y x' - loss s y x =
    2 * ∑ i ∈ s, ⟪dev s y i, dev s x i - dev s x' i⟫ := by
  simp only [inner_sub_right, sum_sub_distrib]
  linarith [gain s y x, gain s y x']

@[simp] theorem isolated (i : I) (y x : I → E) : loss {i} y x = 0 := by
  simp [loss, energy, dev, avg]

/-- Independent, uniform matching within a group pays both energies.
This benchmark differs from a single fixed cyclic permutation. -/
theorem scrambled (s : Finset I) (y x : I → E) :
    (∑ i ∈ s, ∑ j ∈ s, ‖dev s y i - dev s x j‖^2) =
      s.card * (energy s (dev s y) + energy s (dev s x)) := by
  simp only [energy, norm_sub_sq_real, sum_sub_distrib, sum_add_distrib, ← mul_sum,
    ← inner_sum, balance, inner_zero_right, mul_zero, sub_zero, sum_const, nsmul_eq_mul]
  ring

/-- The gain over exchanging two contributions is a directional margin.
The common offsets and the squared norms cancel. -/
theorem order_margin (y z u v : E) :
    (‖y - v‖^2 + ‖z - u‖^2) - (‖y - u‖^2 + ‖z - v‖^2) =
    2 * ⟪y - z, u - v⟫ := by
  simp only [norm_sub_sq_real, inner_sub_left, inner_sub_right]
  ring

/-- A sufficient condition to preserve the two-way decision under any
teacher measurement errors of the stated combined size. -/
theorem confidence (y z u v u' v' : E)
    (h : ‖y - z‖ * (‖u - u'‖ + ‖v - v'‖) < ⟪y - z, u - v⟫) :
    ‖y - u'‖^2 + ‖z - v'‖^2 < ‖y - v'‖^2 + ‖z - u'‖^2 := by
  have b : ⟪y - z, u - v - (u' - v')⟫ < ⟪y - z, u - v⟫ := by
    refine lt_of_le_of_lt ((real_inner_le_norm (y - z) _).trans ?_) h
    refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
    rw [show u - v - (u' - v') = (u - u') - (v - v') by abel]
    exact norm_sub_le _ _
  rw [inner_sub_right] at b
  linarith [order_margin y z u' v']

end IlmTheory.GlyphContrast
