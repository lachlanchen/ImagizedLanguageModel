import IlmTheory.Tilt
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.Inv

/-!
# Backward dynamics: what a gradient step does to the predictor

The other modules say where learning can end (ceilings and optima). This one says
how it gets there: the exact first-order effect of a gradient step on the
quantities the model is built from.

* `tilt_loss_deriv` : along any direction `v`, the derivative of the tilted
  log-loss is `∑ v (q − p)`. The backward signal at every candidate is the error
  `q − p`, which is local, signed and bounded (the delta rule).
* `tilt_descent` : along the gradient-flow direction `v = p − q` the loss
  decreases at rate exactly `∑ (p − q)²`, and the flow stops only at `q = p`.
* `replicator` : under that flow each log-probability moves by `v_y − E_q v`,
  which is the replicator equation of evolutionary dynamics with fitness `p − q`.
* `gate_deriv`, `gate_curvature`, `gate_slope_zero` : the log-loss of a mixture
  gate `b = (1−γ)a + γc` has slope `−∑ p (c−a)/b` and non-negative curvature
  `∑ p (c−a)²/b²`. At `γ = 0` the slope is `1 − E_p[c/a]`, so the gate opens
  exactly when the pointer's expected likelihood ratio exceeds one.
* `softmax_grad`, `logit_step` : for logits linear in parameters `θ`, the gradient
  step with backward signal `g = q − 1_y` changes every logit by
  `−η ∑_{c'} K(c,c') g(c')`. Here `K(c,c') = ⟨∂s_c, ∂s_{c'}⟩` is the
  lexicon's tangent kernel.
* `table_local` : a table lexicon has a diagonal kernel, so an update moves only
  the logits whose own error is non-zero, and characters never share evidence.
* `identical_glyphs_same_update` : characters with identical features receive
  identical updates.
* `single_example_transfer` : after one example with target `y`, character `c`
  gains `η K(c,y)` minus a `q`-weighted average. Visual relatives of the target
  learn from its examples.
* `ce_gap_eq_kl_gap` : the log-loss gain of a prior over a uniform spread equals
  `KL(p‖u) − KL(p‖π)`. A table can only spread its unknown mass uniformly; a
  pixel prior gains exactly by how much closer it is to the truth.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

variable {Y : Type*} [Fintype Y]

lemma hasDerivAt_partition_line (w r v : Y → ℝ) (t : ℝ) :
    HasDerivAt (fun s => ∑ y, w y * Real.exp (r y + s * v y))
      (∑ y, w y * (Real.exp (r y + t * v y) * v y)) t := by
  apply HasDerivAt.sum
  intro y _
  have h1 : HasDerivAt (fun s => r y + s * v y) (v y) t := by
    simpa using ((hasDerivAt_id' t).mul_const (v y)).const_add (r y)
  exact h1.exp.const_mul (w y)

lemma partition_line_pos [Nonempty Y] (w r v : Y → ℝ) (hw : ∀ y, 0 < w y) (t : ℝ) :
    0 < ∑ y, w y * Real.exp (r y + t * v y) :=
  Finset.sum_pos (fun y _ => mul_pos (hw y) (Real.exp_pos _)) Finset.univ_nonempty

/-- The log-partition along the line `r + t v` has derivative `E_q v` at `t = 0`. -/
theorem logZ_line_deriv [Nonempty Y] (w r v : Y → ℝ) (hw : ∀ y, 0 < w y) :
    HasDerivAt (fun t => Real.log (∑ y, w y * Real.exp (r y + t * v y)))
      (∑ y, tilt w r y * v y) 0 := by
  have h := (hasDerivAt_partition_line w r v 0).log (partition_line_pos w r v hw 0).ne'
  convert h using 1
  simp only [zero_mul, add_zero, tilt, partition]
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun y _ => ?_
  ring

lemma neg_log_tilt [Nonempty Y] (w r : Y → ℝ) (hw : ∀ y, 0 < w y) (y : Y) :
    -Real.log (tilt w r y) = -Real.log (w y) - r y + Real.log (partition w r) := by
  have hZ : 0 < partition w r := by
    simpa [partition] using partition_line_pos w r (fun _ => 0) hw 0
  unfold tilt
  rw [Real.log_div (mul_pos (hw y) (Real.exp_pos _)).ne' hZ.ne',
    Real.log_mul (hw y).ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

/-- Log-loss of the truth `p` under the tilt of `w` by `r`. -/
noncomputable def tiltLoss (p w r : Y → ℝ) : ℝ := ∑ y, p y * (-Real.log (tilt w r y))

lemma tiltLoss_line [Nonempty Y] (p w r v : Y → ℝ) (hw : ∀ y, 0 < w y) (hp1 : ∑ y, p y = 1)
    (t : ℝ) :
    tiltLoss p w (fun y => r y + t * v y) =
      (∑ y, p y * (-Real.log (w y))) - (∑ y, p y * (r y + t * v y)) +
        Real.log (∑ y, w y * Real.exp (r y + t * v y)) := by
  unfold tiltLoss
  simp only [neg_log_tilt w _ hw, partition]
  have : ∀ y, p y * (-Real.log (w y) - (r y + t * v y) +
      Real.log (∑ z, w z * Real.exp (r z + t * v z))) =
      p y * (-Real.log (w y)) - p y * (r y + t * v y) +
        p y * Real.log (∑ z, w z * Real.exp (r z + t * v z)) := fun y => by ring
  simp only [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hp1, one_mul]

/-- **The backward signal is the error.** The directional derivative of the
tilted log-loss along `v` is `∑ v (q − p)`. -/
theorem tilt_loss_deriv [Nonempty Y] (p w r v : Y → ℝ) (hw : ∀ y, 0 < w y)
    (hp1 : ∑ y, p y = 1) :
    HasDerivAt (fun t => tiltLoss p w (fun y => r y + t * v y))
      (∑ y, v y * (tilt w r y - p y)) 0 := by
  have hlin : HasDerivAt (fun t => ∑ y, p y * (r y + t * v y)) (∑ y, p y * v y) 0 := by
    apply HasDerivAt.sum
    intro y _
    have h1 : HasDerivAt (fun s => r y + s * v y) (v y) 0 := by
      simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (v y)).const_add (r y)
    exact h1.const_mul (p y)
  have h := ((hasDerivAt_const (0 : ℝ) (∑ y, p y * (-Real.log (w y)))).sub hlin).add
    (logZ_line_deriv w r v hw)
  have hfun : (fun t => tiltLoss p w (fun y => r y + t * v y)) =
      fun t => (∑ y, p y * (-Real.log (w y))) - (∑ y, p y * (r y + t * v y)) +
        Real.log (∑ y, w y * Real.exp (r y + t * v y)) :=
    funext fun t => tiltLoss_line p w r v hw hp1 t
  rw [hfun]
  convert h using 1
  simp only [mul_sub, Finset.sum_sub_distrib, zero_sub]
  rw [show ∑ y, v y * tilt w r y = ∑ y, tilt w r y * v y from
    Finset.sum_congr rfl fun y _ => mul_comm _ _,
    show ∑ y, v y * p y = ∑ y, p y * v y from Finset.sum_congr rfl fun y _ => mul_comm _ _]
  ring

/-- **Gradient flow is a descent with rate ‖p − q‖².** Along `v = p − q` the
loss falls at exactly `∑ (p − q)²`. -/
theorem tilt_descent [Nonempty Y] (p w r : Y → ℝ) (hw : ∀ y, 0 < w y) (hp1 : ∑ y, p y = 1) :
    HasDerivAt (fun t => tiltLoss p w (fun y => r y + t * (p y - tilt w r y)))
      (-∑ y, (p y - tilt w r y) ^ 2) 0 := by
  convert tilt_loss_deriv p w r (fun y => p y - tilt w r y) hw hp1 using 1
  rw [← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun y _ => by ring

/-- The descent rate vanishes only at the truth: the flow's only rest point is `q = p`. -/
theorem tilt_descent_rest (p w r : Y → ℝ) :
    (-∑ y, (p y - tilt w r y) ^ 2) ≤ 0 ∧
      ((-∑ y, (p y - tilt w r y) ^ 2) = 0 ↔ ∀ y, tilt w r y = p y) := by
  have hnn : 0 ≤ ∑ y, (p y - tilt w r y) ^ 2 := Finset.sum_nonneg fun y _ => sq_nonneg _
  refine ⟨by linarith, ?_⟩
  constructor
  · intro h y
    have h0 : ∑ y, (p y - tilt w r y) ^ 2 = 0 := by linarith
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun y _ => sq_nonneg (p y - tilt w r y))).1 h0 y
      (Finset.mem_univ y)
    nlinarith [sq_nonneg (p y - tilt w r y)]
  · intro h
    simp [h]

/-- **Replicator form.** Under the line `r + t v`, each log-probability moves by
`v y − E_q v`. With `v = p − q` this is the replicator equation with fitness `p − q`. -/
theorem replicator [Nonempty Y] (w r v : Y → ℝ) (hw : ∀ y, 0 < w y) (y : Y) :
    HasDerivAt (fun t => Real.log (tilt w (fun z => r z + t * v z) y))
      (v y - ∑ z, tilt w r z * v z) 0 := by
  have hfun : (fun t => Real.log (tilt w (fun z => r z + t * v z) y)) =
      fun t => Real.log (w y) + (r y + t * v y) -
        Real.log (∑ z, w z * Real.exp (r z + t * v z)) := by
    funext t
    have := neg_log_tilt w (fun z => r z + t * v z) hw y
    simp only [partition] at this
    linarith
  rw [hfun]
  have h1 : HasDerivAt (fun s => r y + s * v y) (v y) 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (v y)).const_add (r y)
  have h := ((hasDerivAt_const (0 : ℝ) (Real.log (w y))).add h1).sub (logZ_line_deriv w r v hw)
  convert h using 1
  ring

/-! ## The gate of a mixture -/

/-- Log-loss of the gated mixture `b = (1 − γ) a + γ c`. -/
noncomputable def gateLoss (p a c : Y → ℝ) (γ : ℝ) : ℝ :=
  ∑ y, p y * (-Real.log ((1 - γ) * a y + γ * c y))

/-- Slope of the gate loss. -/
noncomputable def gateSlope (p a c : Y → ℝ) (γ : ℝ) : ℝ :=
  -∑ y, p y * ((c y - a y) / ((1 - γ) * a y + γ * c y))

lemma hasDerivAt_mix (a c : ℝ) (γ : ℝ) :
    HasDerivAt (fun g => (1 - g) * a + g * c) (c - a) γ := by
  have h := (((hasDerivAt_id' γ).const_sub 1).mul_const a).add ((hasDerivAt_id' γ).mul_const c)
  convert h using 1
  ring

theorem gate_deriv (p a c : Y → ℝ) (γ : ℝ) (hb : ∀ y, 0 < (1 - γ) * a y + γ * c y) :
    HasDerivAt (gateLoss p a c) (gateSlope p a c γ) γ := by
  unfold gateLoss gateSlope
  rw [← Finset.sum_neg_distrib]
  apply HasDerivAt.sum
  intro y _
  have h := (((hasDerivAt_mix (a y) (c y) γ).log (hb y).ne').neg).const_mul (p y)
  convert h using 1
  ring

/-- **The gate loss has non-negative curvature**: its slope has derivative
`∑ p (c − a)² / b²`, so every stationary gate is a minimum. -/
theorem gate_curvature (p a c : Y → ℝ) (γ : ℝ) (hb : ∀ y, 0 < (1 - γ) * a y + γ * c y) :
    HasDerivAt (gateSlope p a c)
      (∑ y, p y * ((c y - a y) ^ 2 / ((1 - γ) * a y + γ * c y) ^ 2)) γ := by
  unfold gateSlope
  rw [← neg_neg (∑ y, p y * ((c y - a y) ^ 2 / ((1 - γ) * a y + γ * c y) ^ 2)),
    ← Finset.sum_neg_distrib]
  apply HasDerivAt.neg
  apply HasDerivAt.sum
  intro y _
  have hinv := (hasDerivAt_mix (a y) (c y) γ).inv (hb y).ne'
  have h := (hinv.const_mul (c y - a y)).const_mul (p y)
  have hfun : (fun g => p y * ((c y - a y) / ((1 - g) * a y + g * c y))) =
      fun g => p y * ((c y - a y) * ((1 - g) * a y + g * c y)⁻¹) := by
    funext g; rw [div_eq_mul_inv]
  rw [hfun]
  convert h using 1
  ring

theorem gate_curvature_nonneg (p a c : Y → ℝ) (hp : ∀ y, 0 ≤ p y) (γ : ℝ) :
    0 ≤ ∑ y, p y * ((c y - a y) ^ 2 / ((1 - γ) * a y + γ * c y) ^ 2) :=
  Finset.sum_nonneg fun y _ => mul_nonneg (hp y) (div_nonneg (sq_nonneg _) (sq_nonneg _))

/-- **When the gate opens.** At `γ = 0` the slope is `1 − E_p[c/a]`: the loss
falls as the gate opens exactly when the pointer's expected likelihood ratio
against the base exceeds one. -/
theorem gate_slope_zero (p a c : Y → ℝ) (ha : ∀ y, 0 < a y) (hp1 : ∑ y, p y = 1) :
    gateSlope p a c 0 = 1 - ∑ y, p y * (c y / a y) := by
  unfold gateSlope
  have : ∀ y, p y * ((c y - a y) / ((1 - 0) * a y + 0 * c y)) = p y * (c y / a y) - p y := by
    intro y
    have := (ha y).ne'
    field_simp
    ring
  simp only [this, Finset.sum_sub_distrib, hp1]
  ring

/-! ## The lexicon's tangent kernel -/

variable {C : Type*} [Fintype C] [DecidableEq C] {m : ℕ}

/-- Logits linear in the parameters: `s θ c = ∑ₖ A c k θₖ`, with
`A c k = ⟨h, ∂e(c)/∂θₖ⟩` for context state `h`. -/
def logit (A : C → Fin m → ℝ) (θ : Fin m → ℝ) (c : C) : ℝ := ∑ k, A c k * θ k

/-- One gradient step with backward signal `g` at every character. -/
def gradStep (A : C → Fin m → ℝ) (θ : Fin m → ℝ) (η : ℝ) (g : C → ℝ) : Fin m → ℝ :=
  fun k => θ k - η * ∑ c, g c * A c k

/-- Tangent kernel of the lexicon at context `h`. -/
def kernel (A : C → Fin m → ℝ) (c c' : C) : ℝ := ∑ k, A c k * A c' k

/-- One-hot truth at the target. -/
def onehot (y : C) (c : C) : ℝ := if c = y then 1 else 0

lemma logit_line (A : C → Fin m → ℝ) (θ u : Fin m → ℝ) (t : ℝ) :
    logit A (fun k => θ k + t * u k) = fun c => logit A θ c + t * logit A u c := by
  funext c
  simp only [logit, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun k _ => by ring

/-- **The softmax gradient is the error times the features.** Along `u`, the
log-loss of target `y` has derivative `∑ₖ uₖ ∑_c (q c − 1[c = y]) A c k`. So
`gradStep` with `g = q − 1_y` is exactly a gradient step. -/
theorem softmax_grad [Nonempty C] (A : C → Fin m → ℝ) (θ u : Fin m → ℝ) (y : C) :
    HasDerivAt (fun t => tiltLoss (onehot y) (fun _ => 1) (logit A (fun k => θ k + t * u k)))
      (∑ k, u k * ∑ c, (tilt (fun _ => 1) (logit A θ) c - onehot y c) * A c k) 0 := by
  have hp1 : ∑ c, onehot y c = 1 := by simp [onehot]
  have h := tilt_loss_deriv (onehot y) (fun _ => (1 : ℝ)) (logit A θ) (logit A u)
    (fun _ => one_pos) hp1
  simp only [logit_line]
  convert h using 1
  simp only [logit, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun k _ => by ring

/-- **Kernel form of one step.** Every logit changes by `−η ∑ K(c,c') g(c')`. -/
theorem logit_step (A : C → Fin m → ℝ) (θ : Fin m → ℝ) (η : ℝ) (g : C → ℝ) (c : C) :
    logit A (gradStep A θ η g) c - logit A θ c = -η * ∑ c', kernel A c c' * g c' := by
  simp only [logit, gradStep, kernel, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum,
    Finset.sum_mul]
  rw [Finset.sum_comm]
  rw [show ∀ a b : ℝ, a - b - a = -b from fun a b => by ring]
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun c' _ => ?_
  rw [← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- **A table is local.** With a diagonal kernel, a step moves each logit only by
its own error: no character learns from another's examples. -/
theorem table_local (A : C → Fin m → ℝ) (θ : Fin m → ℝ) (η : ℝ) (g : C → ℝ) (c : C)
    (hdiag : ∀ c', c' ≠ c → kernel A c c' = 0) :
    logit A (gradStep A θ η g) c - logit A θ c = -η * (kernel A c c * g c) := by
  rw [logit_step, Finset.sum_eq_single c (fun c' _ h => by rw [hdiag c' h, zero_mul])
    (fun h => absurd (Finset.mem_univ c) h)]

/-- A one-row-per-character lexicon has a diagonal kernel. -/
theorem table_kernel_diag (h : Fin m → ℝ) (row : C → Fin m → Prop) [∀ c k, Decidable (row c k)]
    (disjoint : ∀ c c' k, c ≠ c' → row c k → ¬ row c' k) (c c' : C) (hne : c' ≠ c) :
    kernel (fun c k => if row c k then h k else 0) c c' = 0 := by
  unfold kernel
  refine Finset.sum_eq_zero fun k _ => ?_
  by_cases h1 : row c k
  · have : ¬ row c' k := disjoint c c' k (Ne.symm hne) h1
    simp [h1, this]
  · simp [h1]

/-- Characters with identical features (for a pixel lexicon: identical images)
receive identical updates. -/
theorem identical_glyphs_same_update (A : C → Fin m → ℝ) (θ : Fin m → ℝ) (η : ℝ) (g : C → ℝ)
    (c c' : C) (hsame : A c = A c') :
    logit A (gradStep A θ η g) c - logit A θ c = logit A (gradStep A θ η g) c' - logit A θ c' := by
  rw [logit_step, logit_step]
  simp [kernel, hsame]

/-- **Learning from a relative.** After one example with target `y`, character
`c` gains `η K(c,y)` minus the `q`-weighted kernel average. A character that
shares structure with the target moves up with it, even if it never occurs. -/
theorem single_example_transfer (A : C → Fin m → ℝ) (θ : Fin m → ℝ) (η : ℝ) (q : C → ℝ)
    (y c : C) :
    logit A (gradStep A θ η (fun c' => q c' - onehot y c')) c - logit A θ c =
      η * kernel A c y - η * ∑ c', kernel A c c' * q c' := by
  rw [logit_step]
  simp only [mul_sub, Finset.sum_sub_distrib, onehot, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, if_true]
  ring

/-! ## Priors over unseen characters -/

/-- **The gain of a prior over a uniform spread is a difference of KLs.** For
positive `q₁, q₂`, `CE(p, q₁) − CE(p, q₂) = KL(p‖q₁) − KL(p‖q₂)`. With `q₁`
uniform over unseen characters (all a table can do) and `q₂` a pixel prior, the
gain is positive exactly when the prior is closer to the truth than uniform. -/
theorem ce_gap_eq_kl_gap {ι : Type*} [Fintype ι] (p q₁ q₂ : ι → ℝ) (h₁ : ∀ i, 0 < q₁ i)
    (h₂ : ∀ i, 0 < q₂ i) :
    crossEntropy p q₁ - crossEntropy p q₂ = kl p q₁ - kl p q₂ := by
  unfold crossEntropy kl
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hp : p i = 0
  · simp [hp]
  · rw [Real.log_div hp (h₁ i).ne', Real.log_div hp (h₂ i).ne']
    ring

end IlmTheory
