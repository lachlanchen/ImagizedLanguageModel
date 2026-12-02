import Mathlib

namespace DerivationGate

/-- The source-conditioned distribution of visible surfaces interpolates
a pretrained prose writer and a lexical transformation model. -/
def mix (a base derivation : ℝ) : ℝ := (1-a)*base + a*derivation

/-- The candidate margin has to recover the actual probability deficit. -/
theorem reverses_iff (a target rival derivedTarget derivedRival : ℝ) :
    mix a rival derivedRival ≤ mix a target derivedTarget ↔
      rival-target ≤ a*((rival-target)+(derivedTarget-derivedRival)) := by
  unfold mix
  constructor <;> intro h <;> linarith only [h]

/-- This necessary and sufficient gate size holds for an old losing target
and a transformation branch which favours it. Reaching a target is insufficient
unless the transformation branch assigns it enough relative mass. -/
theorem required_gate (a t r u v : ℝ) (old : t < r) (new : v < u) :
    mix a r v ≤ mix a t u ↔ (r-t)/((r-t)+(u-v)) ≤ a := by
  rw [reverses_iff]
  exact (div_le_iff₀ (by linarith : 0 < (r-t)+(u-v))).symm

/-- If both branches prefer the rival, interpolation with retained old
mass cannot reverse the decision, even if the target is in both supports. -/
theorem both_prefer_rival (a t r u v : ℝ) (ha : 0 ≤ a) (retain : a < 1)
    (old : t < r) (new : u ≤ v) : mix a t u < mix a r v := by
  unfold mix
  exact add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left old (by linarith)) (mul_le_mul_of_nonneg_left new ha)

#print axioms reverses_iff
#print axioms required_gate
#print axioms both_prefer_rival
end DerivationGate
