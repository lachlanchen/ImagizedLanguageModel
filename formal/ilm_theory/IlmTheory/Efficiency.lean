import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# How much text a given quality costs (E14c, E22)

If the test loss of a learner after `n` training symbols follows a power law
`h + A * n ^ (-γ)`, then the data needed for any quality is a formula, and so is
the ratio of two learners' needs. Two learners with the same exponent differ by
a constant factor at every quality; with different exponents the factor grows
as a power of `n`. Halving the excess loss always costs the factor `2 ^ (1 / γ)`.
-/

namespace IlmTheory

open Real

/-- A power-law learning curve: the loss after `n` training symbols. -/
noncomputable def curve (h A γ n : ℝ) : ℝ := h + A * n ^ (-γ)

theorem rpow_scale {c n γ : ℝ} (hc : 0 < c) (hn : 0 < n) (hγ : γ ≠ 0) :
    (c ^ (1 / γ) * n) ^ (-γ) = c⁻¹ * n ^ (-γ) := by
  rw [Real.mul_rpow (Real.rpow_nonneg hc.le _) hn.le, ← Real.rpow_mul hc.le]
  have h1 : 1 / γ * -γ = -1 := by field_simp
  rw [h1, Real.rpow_neg_one]

/-- Equal exponents: the second learner needs the same constant multiple of the
first learner's data at every quality. -/
theorem constant_multiplier {h A₁ A₂ γ n : ℝ} (hA₁ : 0 < A₁) (hA₂ : 0 < A₂) (hγ : 0 < γ)
    (hn : 0 < n) : curve h A₂ γ ((A₂ / A₁) ^ (1 / γ) * n) = curve h A₁ γ n := by
  unfold curve
  rw [rpow_scale (div_pos hA₂ hA₁) hn hγ.ne']
  field_simp

/-- Unequal exponents: the data the second learner needs to match the first at `n`. -/
theorem multiplier_unequal_exponents {h A₁ A₂ γ₁ γ₂ n : ℝ} (hA₁ : 0 < A₁) (hA₂ : 0 < A₂)
    (hγ₂ : 0 < γ₂) (hn : 0 < n) :
    curve h A₂ γ₂ ((A₂ / A₁) ^ (1 / γ₂) * n ^ (γ₁ / γ₂)) = curve h A₁ γ₁ n := by
  unfold curve
  rw [rpow_scale (div_pos hA₂ hA₁) (Real.rpow_pos_of_pos hn _) hγ₂.ne', ← Real.rpow_mul hn.le]
  have h1 : γ₁ / γ₂ * -γ₂ = -γ₁ := by field_simp
  rw [h1]
  field_simp

/-- With a larger exponent the first learner's advantage grows without bound: the
multiplier `n ^ (γ₁ / γ₂ - 1)` increases with `n`. -/
theorem multiplier_grows {γ₁ γ₂ n m : ℝ} (hγ₂ : 0 < γ₂) (h12 : γ₂ < γ₁) (hn : 0 < n)
    (hnm : n < m) : n ^ (γ₁ / γ₂ - 1) < m ^ (γ₁ / γ₂ - 1) := by
  apply Real.rpow_lt_rpow hn.le hnm
  have : 1 < γ₁ / γ₂ := (one_lt_div hγ₂).mpr h12
  linarith

/-- Halving the excess loss costs the factor `2 ^ (1 / γ)` in data. -/
theorem halving_cost {h A γ n : ℝ} (hγ : 0 < γ) (hn : 0 < n) :
    curve h A γ ((2 : ℝ) ^ (1 / γ) * n) - h = (curve h A γ n - h) / 2 := by
  unfold curve
  rw [rpow_scale (by norm_num) hn hγ.ne']
  ring

/-- The data that reaches an excess loss `ε`. -/
theorem data_for_quality {h A γ ε : ℝ} (hA : 0 < A) (hγ : 0 < γ) (hε : 0 < ε) :
    curve h A γ ((A / ε) ^ (1 / γ)) = h + ε := by
  unfold curve
  have key := rpow_scale (div_pos hA hε) one_pos hγ.ne'
  rw [mul_one, Real.one_rpow, mul_one] at key
  rw [key]
  field_simp

/-- More data never hurts a power-law learner. -/
theorem curve_antitone {h A γ n m : ℝ} (hA : 0 ≤ A) (hγ : 0 ≤ γ) (hn : 0 < n) (hnm : n ≤ m) :
    curve h A γ m ≤ curve h A γ n := by
  unfold curve
  have : m ^ (-γ) ≤ n ^ (-γ) := Real.rpow_le_rpow_of_exponent_nonpos hn hnm (by linarith)
  nlinarith

/-- The limit `h` is a floor: no amount of data takes the curve below it. -/
theorem curve_above_floor {h A γ n : ℝ} (hA : 0 ≤ A) (hn : 0 ≤ n) : h ≤ curve h A γ n := by
  unfold curve
  have : 0 ≤ n ^ (-γ) := Real.rpow_nonneg hn _
  nlinarith

/-- A lower floor beats any exponent: for a quality strictly between the two floors,
the learner with the lower floor reaches it with a finite amount of data, and the
other stays above it however much data it is given. -/
theorem lower_floor_wins {h₁ h₂ A₁ A₂ γ₁ γ₂ Q : ℝ} (hA₁ : 0 ≤ A₁) (hA₂ : 0 < A₂) (hγ₂ : 0 < γ₂)
    (hQ₂ : h₂ < Q) (hQ₁ : Q < h₁) :
    (∀ n, 0 ≤ n → Q < curve h₁ A₁ γ₁ n) ∧ ∃ m, 0 < m ∧ curve h₂ A₂ γ₂ m = Q := by
  refine ⟨fun n hn => lt_of_lt_of_le hQ₁ (curve_above_floor hA₁ hn), ⟨(A₂ / (Q - h₂)) ^ (1 / γ₂), ?_, ?_⟩⟩
  · exact Real.rpow_pos_of_pos (div_pos hA₂ (sub_pos.mpr hQ₂)) _
  · rw [data_for_quality hA₂ hγ₂ (sub_pos.mpr hQ₂)]
    ring

end IlmTheory
