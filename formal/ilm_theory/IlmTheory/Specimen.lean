import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Meaning invariance versus specimen fidelity

Let two historical specimens `s₁ ≠ s₂` both realise the character 言. A
question about *meaning* has the same answer for both; a request for *the
inscription on this page* has different answers.

* `invariant_state_fails` : a state that is invariant across the two specimens
  (as a good typeface-invariant meaning state must be) cannot answer the
  specimen request for both.
* `two_answer_logloss` : with the two specimens equally likely, any predictor
  of the specimen from such a state pays at least `log 2` nats (one bit) per
  request, irrespective of model size or training.
* `two_part_state` : a state made of an invariant meaning code *plus* a pointer
  into the source pixels answers both tasks exactly. The pointer costs
  `log₂ (#addressable locations)` bits and no learned shape memory.

Design consequence: do not ask one compact invariant vector to carry both jobs.
Keep addressable access to source pixels alongside the language state.
-/

namespace IlmTheory

theorem invariant_state_fails {S Rr A : Type*} (φ : S → Rr) (task : S → A) (s₁ s₂ : S)
    (hinv : φ s₁ = φ s₂) (hne : task s₁ ≠ task s₂) (f : Rr → A) :
    f (φ s₁) ≠ task s₁ ∨ f (φ s₂) ≠ task s₂ := by
  by_contra h
  push_neg at h
  exact hne (by rw [← h.1, ← h.2, hinv])

/-- If two distinct answers share one input to the predictor, the average
log-loss over the two is at least `log 2`. -/
theorem two_answer_logloss (q₁ q₂ : ℝ) (h₁ : 0 < q₁) (h₂ : 0 < q₂) (hsum : q₁ + q₂ ≤ 1) :
    Real.log 2 ≤ (-Real.log q₁ - Real.log q₂) / 2 := by
  have hprod : q₁ * q₂ ≤ (1 / 2) ^ 2 := by nlinarith [sq_nonneg (q₁ - q₂)]
  have hlog : Real.log (q₁ * q₂) ≤ Real.log ((1 / 2) ^ 2) :=
    Real.log_le_log (mul_pos h₁ h₂) hprod
  rw [Real.log_mul h₁.ne' h₂.ne', Real.log_pow, one_div, Real.log_inv] at hlog
  push_cast at hlog
  linarith

/-- An invariant meaning code together with a source pointer answers both a
meaning question (which factors through the code) and a specimen request
(which reads the pointed pixels) exactly. -/
theorem two_part_state {S Rr A Loc Pix : Type*} (meaning : S → Rr) (ask : Rr → A)
    (pixels : S → Loc → Pix) (ptr : S → Loc) :
    ∃ (decodeMeaning : Rr × Loc → A) (decodeSpecimen : (Rr × Loc) → S → Pix),
      ∀ s, decodeMeaning (meaning s, ptr s) = ask (meaning s) ∧
        decodeSpecimen (meaning s, ptr s) s = pixels s (ptr s) :=
  ⟨fun z => ask z.1, fun z s => pixels s z.2, fun _ => ⟨rfl, rfl⟩⟩

end IlmTheory
