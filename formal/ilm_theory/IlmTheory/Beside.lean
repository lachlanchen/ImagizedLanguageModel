import Mathlib

/-!
# A network trained beside a memory

In E61, E66 and E71 a network is trained on the loss of the joined prediction
`a · P_memory + (1 - a) · P_network` of the token that came. Proved here:

* the gradient of that loss with respect to anything the network depends on is the network's own
  gradient (of the log of its probability) times its responsibility
  `r = (1 - a) P_network / (a P_memory + (1 - a) P_network)` (`joined_log_derivative`,
  `joined_gradient_is_weighted`);
* the responsibility lies between zero and one (`responsibility_nonneg`, `responsibility_le_one`), and
  the better the memory already predicts the token, the smaller it is (`responsibility_antitone`):
  a token the memory already predicts asks little of the network, which is the division of labour the
  tests rest on;
* with no memory (`a = 0`) the responsibility is one and the loss is the network's own
  (`responsibility_without_memory`).
-/

namespace IlmTheory.Beside

/-- The network's share of the joined probability of the token that came. -/
noncomputable def responsibility (a m n : ℝ) : ℝ := (1 - a) * n / (a * m + (1 - a) * n)

/-- The derivative of the log of the joined probability, as the network's probability moves. -/
theorem joined_log_derivative {a m : ℝ} {n : ℝ → ℝ} {n' θ : ℝ} (hn : HasDerivAt n n' θ)
    (hpos : 0 < a * m + (1 - a) * n θ) :
    HasDerivAt (fun x => Real.log (a * m + (1 - a) * n x)) ((1 - a) * n' / (a * m + (1 - a) * n θ)) θ := by
  have h : HasDerivAt (fun x => a * m + (1 - a) * n x) ((1 - a) * n') θ := by
    simpa using (hn.const_mul (1 - a)).const_add (a * m)
  simpa using h.log hpos.ne'

/-- That derivative is the network's own (of the log of its probability) times its responsibility. -/
theorem joined_gradient_is_weighted {a m n n' : ℝ} (hn : 0 < n) (hpos : 0 < a * m + (1 - a) * n) :
    (1 - a) * n' / (a * m + (1 - a) * n) = responsibility a m n * (n' / n) := by
  unfold responsibility
  field_simp
  ring

theorem responsibility_nonneg {a m n : ℝ} (ha : a ≤ 1) (hn : 0 ≤ n) (hpos : 0 < a * m + (1 - a) * n) :
    0 ≤ responsibility a m n := by
  unfold responsibility
  exact div_nonneg (mul_nonneg (by linarith) hn) hpos.le

theorem responsibility_le_one {a m n : ℝ} (ha0 : 0 ≤ a) (hm : 0 ≤ m) (hpos : 0 < a * m + (1 - a) * n) :
    responsibility a m n ≤ 1 := by
  unfold responsibility
  rw [div_le_one hpos]
  nlinarith [mul_nonneg ha0 hm]

/-- The better the memory predicts the token, the less the token asks of the network. -/
theorem responsibility_antitone {a m₁ m₂ n : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hn : 0 ≤ n) (h : m₁ ≤ m₂)
    (hpos : 0 < a * m₁ + (1 - a) * n) : responsibility a m₂ n ≤ responsibility a m₁ n := by
  unfold responsibility
  have hpos2 : 0 < a * m₂ + (1 - a) * n := by nlinarith [mul_le_mul_of_nonneg_left h ha0]
  rw [div_le_div_iff hpos2 hpos]
  have : 0 ≤ (1 - a) * n := mul_nonneg (by linarith) hn
  nlinarith [mul_le_mul_of_nonneg_left h ha0, mul_nonneg this (mul_nonneg ha0 (sub_nonneg.mpr h))]

/-- Without a memory the network carries the whole loss. -/
theorem responsibility_without_memory {m n : ℝ} (hn : 0 < n) : responsibility 0 m n = 1 := by
  unfold responsibility
  simp [hn.ne']

end IlmTheory.Beside
