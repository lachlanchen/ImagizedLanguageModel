import Mathlib

/-!
# Reading in place and reading frozen

The learner is scored while it learns: every line is predicted with what the lines before it taught, and then
learned from. A trained network is scored frozen, on lines kept out of its training. This file says when the two
measures are the same thing.

A text is `N` lines, read in an order `σ` (a permutation of the places). A learner that has read the lines at the
first `t` places is any function of the order that depends on those places only (`ReadsOnly`). The statements are
about sums over all orders: divided by `N!` they are means over an order drawn evenly, which is what a split by a
hash of each line's text stands in for.

* `in_place_eq_frozen`: what the learner stopped before place `t` pays on the line at place `t` is, summed over the
  orders, what it pays on the line at any later place. A line read in place and a line kept out are charged alike.
* `pass_eq_stopped`: so the loss of a pass read in place is the loss, on one line kept out, of the learner stopped
  at each place of the pass in turn.
* `frozen_final_le_pass`: if stopping later is never worse on the line kept out, the learner frozen at the end
  pays at most the mean of the pass: reading in place does not flatter the frozen learner.
* `averaged_le_pass` (convex losses): the mean of the states of a pass pays on a line kept out at most the mean of
  the pass read in place, and `one_pass_within_of_best_fixed`: with a bound `R` on the pass's loss beyond that of
  fixed numbers `u` (`IlmTheory.Mixer`, `IlmTheory.Choice`), the averaged learner is within `R` a pass of `u`
  on a line it has not read. One pass is enough for the parts whose loss is convex: nothing read twice.
* `fixed_order_can_differ`: for one order the two measures can differ (a file whose end is unlike its beginning),
  and `second_pass_is_silent`: a learner that has read every line pays nothing on any of them and everything on a
  line of another text, so what a second reading pays says nothing of a line not read.
-/

open Finset BigOperators

namespace IlmTheory.InPlace

variable {N : ℕ} {X Θ : Type*}

/-- The learner's state depends only on the lines at the places before `t`. -/
def ReadsOnly (t : Fin N) (W : Equiv.Perm (Fin N) → Θ) : Prop :=
  ∀ σ τ : Equiv.Perm (Fin N), (∀ i, i < t → σ i = τ i) → W σ = W τ

/-- A state that does not depend on the text has read nothing. -/
theorem readsOnly_const (t : Fin N) (u : Θ) : ReadsOnly t (fun _ : Equiv.Perm (Fin N) => u) :=
  fun _ _ _ => rfl

/-- A learner that has read the places before `t` has read no place from `t'` on, for `t ≤ t'`. -/
theorem readsOnly_mono {t t' : Fin N} (h : t ≤ t') {W : Equiv.Perm (Fin N) → Θ} (hW : ReadsOnly t W) :
    ReadsOnly t' W :=
  fun σ τ hστ => hW σ τ (fun i hi => hστ i (lt_of_lt_of_le hi h))

/-- **A line read in place and a line kept out are charged alike.** Summed over the orders of the text, the
learner stopped before place `t` pays on the line at place `t` what it pays on the line at a later place `s`. -/
theorem in_place_eq_frozen (x : Fin N → X) (ℓ : Θ → X → ℝ) (W : Equiv.Perm (Fin N) → Θ)
    {t s : Fin N} (hts : t ≤ s) (hW : ReadsOnly t W) :
    ∑ σ : Equiv.Perm (Fin N), ℓ (W σ) (x (σ t)) = ∑ σ : Equiv.Perm (Fin N), ℓ (W σ) (x (σ s)) := by
  have key : ∀ σ : Equiv.Perm (Fin N),
      ℓ (W σ) (x (σ t)) = ℓ (W (σ * Equiv.swap t s)) (x ((σ * Equiv.swap t s) s)) := by
    intro σ
    have h1 : W (σ * Equiv.swap t s) = W σ := by
      apply hW
      intro i hi
      have hit : i ≠ t := ne_of_lt hi
      have his : i ≠ s := ne_of_lt (lt_of_lt_of_le hi hts)
      simp [Equiv.Perm.mul_apply, Equiv.swap_apply_of_ne_of_ne hit his]
    have h2 : (σ * Equiv.swap t s) s = σ t := by
      simp [Equiv.Perm.mul_apply]
    rw [h1, h2]
  exact Fintype.sum_equiv (Equiv.mulRight (Equiv.swap t s)) _ _ key

/-- **A pass read in place is the stopped learner on a line kept out.** Over the places `P` of a pass, all before
the place `s` of a line kept out: the loss of the pass, each line predicted by what stood before it, is the loss on
the line kept out of the learner stopped at each place of the pass in turn. -/
theorem pass_eq_stopped (x : Fin N → X) (ℓ : Θ → X → ℝ) (W : Fin N → Equiv.Perm (Fin N) → Θ)
    (hW : ∀ t, ReadsOnly t (W t)) (s : Fin N) (P : Finset (Fin N)) (hP : ∀ t ∈ P, t ≤ s) :
    ∑ σ : Equiv.Perm (Fin N), ∑ t in P, ℓ (W t σ) (x (σ t))
      = ∑ σ : Equiv.Perm (Fin N), ∑ t in P, ℓ (W t σ) (x (σ s)) := by
  rw [Finset.sum_comm, Finset.sum_comm (s := univ) (t := P)]
  exact Finset.sum_congr rfl (fun t ht => in_place_eq_frozen x ℓ (W t) (hP t ht) (hW t))

/-- **Reading in place does not flatter the frozen learner.** If the learner stopped at the end (`F`) is, on a
line kept out, no worse than the learner stopped at any place of the pass, then `|P|` times what it pays on that
line is at most the loss of the pass read in place. -/
theorem frozen_final_le_pass (x : Fin N → X) (ℓ : Θ → X → ℝ) (W : Fin N → Equiv.Perm (Fin N) → Θ)
    (hW : ∀ t, ReadsOnly t (W t)) (s : Fin N) (P : Finset (Fin N)) (hP : ∀ t ∈ P, t ≤ s)
    (F : Equiv.Perm (Fin N) → Θ)
    (hF : ∀ t ∈ P, ∑ σ : Equiv.Perm (Fin N), ℓ (F σ) (x (σ s)) ≤ ∑ σ : Equiv.Perm (Fin N), ℓ (W t σ) (x (σ s))) :
    (P.card : ℝ) * ∑ σ : Equiv.Perm (Fin N), ℓ (F σ) (x (σ s))
      ≤ ∑ σ : Equiv.Perm (Fin N), ∑ t in P, ℓ (W t σ) (x (σ t)) := by
  rw [pass_eq_stopped x ℓ W hW s P hP, Finset.sum_comm]
  calc (P.card : ℝ) * ∑ σ : Equiv.Perm (Fin N), ℓ (F σ) (x (σ s))
      = ∑ _t in P, ∑ σ : Equiv.Perm (Fin N), ℓ (F σ) (x (σ s)) := by
        rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ∑ t in P, ∑ σ : Equiv.Perm (Fin N), ℓ (W t σ) (x (σ s)) := Finset.sum_le_sum hF

section Convex

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- **The averaged learner on a line kept out.** For a loss convex in the learner's numbers, the mean of the states
of a pass pays on a line kept out, summed over the orders, at most the mean loss of the pass read in place. -/
theorem averaged_le_pass (x : Fin N → X) (ℓ : E → X → ℝ) (hℓ : ∀ z, ConvexOn ℝ Set.univ (fun w => ℓ w z))
    (W : Fin N → Equiv.Perm (Fin N) → E) (hW : ∀ t, ReadsOnly t (W t)) (s : Fin N) (P : Finset (Fin N))
    (hP : ∀ t ∈ P, t ≤ s) (hne : P.Nonempty) :
    ∑ σ : Equiv.Perm (Fin N), ℓ ((P.card : ℝ)⁻¹ • ∑ t in P, W t σ) (x (σ s))
      ≤ (P.card : ℝ)⁻¹ * ∑ σ : Equiv.Perm (Fin N), ∑ t in P, ℓ (W t σ) (x (σ t)) := by
  have hc : (0 : ℝ) < P.card := by exact_mod_cast hne.card_pos
  rw [pass_eq_stopped x ℓ W hW s P hP, Finset.mul_sum]
  refine Finset.sum_le_sum (fun σ _ => ?_)
  have hJ := (hℓ (x (σ s))).map_sum_le (t := P) (w := fun _ => (P.card : ℝ)⁻¹) (p := fun t => W t σ)
    (fun _ _ => (inv_pos.mpr hc).le)
    (by rw [Finset.sum_const, nsmul_eq_mul]; exact mul_inv_cancel₀ hc.ne')
    (fun _ _ => Set.mem_univ _)
  simp only [smul_eq_mul] at hJ
  rw [Finset.smul_sum, Finset.mul_sum]
  exact hJ

/-- **One pass is enough for a convex part.** If on every order the pass read in place pays at most `R` more than
fixed numbers `u` would on the same lines (a regret bound: `IlmTheory.Mixer.unit_within_best_fixed`,
`IlmTheory.Choice.choice_within_best_fixed`), then on a line kept out the averaged learner pays, summed over the
orders, at most what `u` pays there and `R` for every order, divided by the length of the pass. -/
theorem one_pass_within_of_best_fixed (x : Fin N → X) (ℓ : E → X → ℝ)
    (hℓ : ∀ z, ConvexOn ℝ Set.univ (fun w => ℓ w z))
    (W : Fin N → Equiv.Perm (Fin N) → E) (hW : ∀ t, ReadsOnly t (W t)) (s : Fin N) (P : Finset (Fin N))
    (hP : ∀ t ∈ P, t ≤ s) (hne : P.Nonempty) (u : E) (R : ℝ)
    (hR : ∀ σ : Equiv.Perm (Fin N), ∑ t in P, ℓ (W t σ) (x (σ t)) ≤ ∑ t in P, ℓ u (x (σ t)) + R) :
    ∑ σ : Equiv.Perm (Fin N), ℓ ((P.card : ℝ)⁻¹ • ∑ t in P, W t σ) (x (σ s))
      ≤ ∑ σ : Equiv.Perm (Fin N), ℓ u (x (σ s))
        + (Fintype.card (Equiv.Perm (Fin N)) : ℝ) * R / P.card := by
  have hc : (0 : ℝ) < P.card := by exact_mod_cast hne.card_pos
  have h1 := averaged_le_pass x ℓ hℓ W hW s P hP hne
  have h2 : ∑ σ : Equiv.Perm (Fin N), ∑ t in P, ℓ (W t σ) (x (σ t))
      ≤ ∑ σ : Equiv.Perm (Fin N), (∑ t in P, ℓ u (x (σ t)) + R) := Finset.sum_le_sum (fun σ _ => hR σ)
  have h3 : ∑ σ : Equiv.Perm (Fin N), ∑ t in P, ℓ u (x (σ t))
      = (P.card : ℝ) * ∑ σ : Equiv.Perm (Fin N), ℓ u (x (σ s)) := by
    rw [pass_eq_stopped x ℓ (fun _ _ => u) (fun t => readsOnly_const t u) s P hP, Finset.sum_comm,
      Finset.sum_const, nsmul_eq_mul]
  have h4 : ∑ σ : Equiv.Perm (Fin N), (∑ t in P, ℓ u (x (σ t)) + R)
      = (P.card : ℝ) * ∑ σ : Equiv.Perm (Fin N), ℓ u (x (σ s))
        + (Fintype.card (Equiv.Perm (Fin N)) : ℝ) * R := by
    rw [Finset.sum_add_distrib, h3, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  calc ∑ σ : Equiv.Perm (Fin N), ℓ ((P.card : ℝ)⁻¹ • ∑ t in P, W t σ) (x (σ s))
      ≤ (P.card : ℝ)⁻¹ * ∑ σ : Equiv.Perm (Fin N), ∑ t in P, ℓ (W t σ) (x (σ t)) := h1
    _ ≤ (P.card : ℝ)⁻¹ * ((P.card : ℝ) * ∑ σ : Equiv.Perm (Fin N), ℓ u (x (σ s))
          + (Fintype.card (Equiv.Perm (Fin N)) : ℝ) * R) := by
        rw [← h4]
        exact mul_le_mul_of_nonneg_left h2 (inv_pos.mpr hc).le
    _ = ∑ σ : Equiv.Perm (Fin N), ℓ u (x (σ s))
          + (Fintype.card (Equiv.Perm (Fin N)) : ℝ) * R / P.card := by
        field_simp
        ring

end Convex

/-- The loss of a learner that says which line comes next: nothing if it is right, one if it is wrong. -/
def miss [DecidableEq X] (w z : X) : ℝ := if w = z then 0 else 1

/-- **For one order the two measures can differ.** A text of three lines whose last is unlike the first two, read
in its own order by a learner that says the line it read first: in place the second line costs nothing, and the
line kept at the end costs one. The equality of `in_place_eq_frozen` is about the mean over orders, and a file
whose end is unlike its beginning is one order. -/
theorem fixed_order_can_differ :
    ∃ (x : Fin 3 → Bool) (W : Equiv.Perm (Fin 3) → Bool), ReadsOnly 1 W ∧
      miss (W 1) (x ((1 : Equiv.Perm (Fin 3)) 1)) = 0 ∧ miss (W 1) (x ((1 : Equiv.Perm (Fin 3)) 2)) = 1 := by
  refine ⟨![true, true, false], fun σ => ![true, true, false] (σ 0), ?_, ?_, ?_⟩
  · intro σ τ h
    have h0 : σ 0 = τ 0 := h 0 (by decide)
    simp [h0]
  · simp [miss]
  · simp [miss]

/-- What a learner that keeps every line it has read pays: nothing on a line it holds, one on any other. -/
def held [DecidableEq X] (S : Finset X) (z : X) : ℝ := if z ∈ S then 0 else 1

/-- **A second reading is silent.** A learner that has read every line of the text pays nothing on any of them in
any order, and one on every line that is not in the text. What a second pass pays says nothing of a line not
read: the lines must be predicted before they are learned from, or kept out. -/
theorem second_pass_is_silent [DecidableEq X] (x : Fin N → X) :
    (∀ (σ : Equiv.Perm (Fin N)) (t : Fin N), held (univ.image x) (x (σ t)) = 0) ∧
      (∀ z, z ∉ univ.image x → held (univ.image x) z = 1) := by
  constructor
  · intro σ t
    simp [held]
  · intro z hz
    simp only [held, hz, if_false]

end IlmTheory.InPlace
