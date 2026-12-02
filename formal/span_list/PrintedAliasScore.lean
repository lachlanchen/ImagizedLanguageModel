import Mathlib

namespace PrintedAliasScore

/-- The probability law over a finite collection of code points sharing the
same printed cell, restricted to its fibre. -/
theorem conserve {A : Type*} (fibre : Finset A) (mass : ℝ)
    (nonempty : fibre.Nonempty) :
    (∑ _a ∈ fibre, mass / (fibre.card : ℝ)) = mass := by
  have hc : (fibre.card : ℝ) ≠ 0 := by exact_mod_cast (Finset.card_ne_zero.mpr nonempty)
  simp [div_eq_mul_inv, nsmul_eq_mul, mul_comm, mul_left_comm, hc]

/-- Dividing a seen bitmap's mass uniformly among its aliases produces
this exact per-target increase in base-two code length. -/
theorem code_length (p n : ℝ) (hp : 0 < p) (hn : 0 < n) :
    -(Real.log (p/n)) / Real.log 2 =
      -(Real.log p) / Real.log 2 + Real.log n / Real.log 2 := by
  rw [Real.log_div hp.ne' hn.ne']
  ring

#print axioms conserve
#print axioms code_length
end PrintedAliasScore
