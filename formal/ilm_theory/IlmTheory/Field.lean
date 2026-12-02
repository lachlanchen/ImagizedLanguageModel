import Mathlib

/-!
# A field of meaning images: superposition, decay, stability

The `field` option of the view mixer (`ilm/mixer.py`) keeps, at each of a few time scales, a vector that every
sign read adds its own vector to, after the vector already there has decayed by a factor `l`:
`h (t + 1) = l • h t + u t`. This is a leaky integrator, the simplest damped linear dynamical system, and a
bank of them at several decays is a memory of the passage at several time scales.

Proved here, for vectors in any real normed space:

* the field is the superposition of the signs' vectors, each weighted by the decay raised to its age
  (`field_closed_form`): the meaning of a context as the superposition of the images of its signs, with
  recency as the weight;
* the field of a sum of assignments is the sum of their fields (`field_add`), and scales with them
  (`field_smul`): the superposition principle of linear physics;
* with `0 ≤ l < 1` and every vector of length at most one, the field never exceeds `1 / (1 - l)` in length,
  whatever the text (`field_bounded`): the damped system is stable, so the linear units that read it work on
  bounded inputs and the regret bound of `IlmTheory.Mixer.unit_within_best_fixed_weights` applies to them.
-/

namespace IlmTheory.Field

open Finset

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The field after `t` signs, the vectors of the signs being `u 0, u 1, …`. -/
def field (l : ℝ) (u : ℕ → E) : ℕ → E
  | 0 => 0
  | t + 1 => l • field l u t + u t

theorem field_closed_form (l : ℝ) (u : ℕ → E) (t : ℕ) :
    field l u t = ∑ k in range t, l ^ (t - 1 - k) • u k := by
  induction t with
  | zero => simp [field]
  | succ t ih =>
    rw [field, ih, smul_sum, sum_range_succ]
    congr 1
    · apply sum_congr rfl
      intro k hk
      have hk' : k < t := mem_range.mp hk
      rw [smul_smul, ← pow_succ']
      congr 2
      omega
    · simp

theorem field_add (l : ℝ) (u w : ℕ → E) (t : ℕ) : field l (u + w) t = field l u t + field l w t := by
  induction t with
  | zero => simp [field]
  | succ t ih =>
    simp only [field, ih, Pi.add_apply, smul_add]
    abel

theorem field_smul (l c : ℝ) (u : ℕ → E) (t : ℕ) : field l (c • u) t = c • field l u t := by
  induction t with
  | zero => simp [field]
  | succ t ih =>
    simp only [field, ih, Pi.smul_apply, smul_add, smul_smul, mul_comm l c]

theorem field_bounded {l : ℝ} (hl0 : 0 ≤ l) (hl1 : l < 1) (u : ℕ → E) (hu : ∀ k, ‖u k‖ ≤ 1) (t : ℕ) :
    ‖field l u t‖ ≤ 1 / (1 - l) := by
  have h1 : 0 < 1 - l := by linarith
  induction t with
  | zero => simp only [field, norm_zero]; exact div_nonneg zero_le_one h1.le
  | succ t ih =>
    calc ‖field l u (t + 1)‖ = ‖l • field l u t + u t‖ := rfl
      _ ≤ ‖l • field l u t‖ + ‖u t‖ := norm_add_le _ _
      _ = l * ‖field l u t‖ + ‖u t‖ := by rw [norm_smul, Real.norm_of_nonneg hl0]
      _ ≤ l * (1 / (1 - l)) + 1 := by gcongr; exact hu t
      _ = 1 / (1 - l) := by field_simp

end IlmTheory.Field
