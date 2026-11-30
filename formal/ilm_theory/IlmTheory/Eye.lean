import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# The reading eye (E39)

A person who knows a character in one form reads it in a typeface never seen
before. What does not change between typefaces is not memorised; it is built into
the description the eye gives of a shape. This file proves the invariances of the
three steps of that description, and what they are worth in examples.

* `cumInk_strictMono_invariant` : the cumulative-ink coordinate of a point (the
  ink at or before it along an axis) is unchanged by every strictly increasing
  re-mapping of that axis. Position, size, width and uneven proportions are all
  such re-mappings (`cumInk_affine_invariant`), so a description computed in
  these coordinates ignores them (`description_stretch_invariant`).
* `cumInk_share_ink_invariant` : as a share of all the ink, the coordinate does
  not depend on how dark the ink is.
* `direction_weight_invariant` : the direction of a gradient does not change when
  its strength does, so stroke directions ignore weight and contrast.
* `window_sum_shift`, `pool_shift_le` : a pooled value over `n` samples moves by
  at most `2 M / n` when the pattern shifts by one sample; wider pooling
  tolerates more displacement.
* `one_example_per_sign` : with an invariant description, one example per sign
  reads every transformed form of every sign.
* `table_needs_every_form` : a reader that only looks forms up needs every
  transformed form stored: `|G| * |S|` examples against `|S|`. The saving is the
  number of transformations.
-/

open Finset

set_option linter.unusedSectionVars false

namespace IlmTheory

section Frame

variable {ι : Type*} [Fintype ι]

/-- The cumulative-ink coordinate of point `i` along one axis: the ink `w` of all
points whose position `x` is at or before its own. -/
noncomputable def cumInk (x w : ι → ℝ) (i : ι) : ℝ := ∑ j, if x j ≤ x i then w j else 0

/-- **Any monotone stretch of the axis leaves the coordinate unchanged.** -/
theorem cumInk_strictMono_invariant (x w : ι → ℝ) (φ : ℝ → ℝ) (hφ : StrictMono φ) (i : ι) :
    cumInk (fun j => φ (x j)) w i = cumInk x w i := by
  unfold cumInk
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [hφ.le_iff_le]

/-- Moving and resizing are such stretches. -/
theorem cumInk_affine_invariant (x w : ι → ℝ) (a b : ℝ) (ha : 0 < a) (i : ι) :
    cumInk (fun j => a * x j + b) w i = cumInk x w i :=
  cumInk_strictMono_invariant x w (fun t => a * t + b)
    (fun s t hst => by have := mul_lt_mul_of_pos_left hst ha; simp only; linarith) i

/-- **A description computed in cumulative-ink coordinates ignores every monotone
stretch of either axis.** `x`, `y` are the positions of the ink along the two axes. -/
theorem description_stretch_invariant {β : Type*} (describe : (ι → ℝ) → (ι → ℝ) → β)
    (x y w : ι → ℝ) (φ ψ : ℝ → ℝ) (hφ : StrictMono φ) (hψ : StrictMono ψ) :
    describe (cumInk (fun j => φ (x j)) w) (cumInk (fun j => ψ (y j)) w) =
      describe (cumInk x w) (cumInk y w) := by
  have h1 : cumInk (fun j => φ (x j)) w = cumInk x w :=
    funext fun i => cumInk_strictMono_invariant x w φ hφ i
  have h2 : cumInk (fun j => ψ (y j)) w = cumInk y w :=
    funext fun i => cumInk_strictMono_invariant y w ψ hψ i
  rw [h1, h2]

/-- Darkening all the ink by a factor scales the coordinate by that factor. -/
theorem cumInk_scale (x w : ι → ℝ) (c : ℝ) (i : ι) :
    cumInk x (fun j => c * w j) i = c * cumInk x w i := by
  unfold cumInk
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> simp

/-- **As a share of all the ink, the coordinate does not depend on how dark the ink is.** -/
theorem cumInk_share_ink_invariant (x w : ι → ℝ) (c : ℝ) (hc : c ≠ 0) (i : ι) :
    cumInk x (fun j => c * w j) i / ∑ j, c * w j = cumInk x w i / ∑ j, w j := by
  rw [cumInk_scale, ← Finset.mul_sum, mul_div_mul_left _ _ hc]

end Frame

section Direction

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- **The direction of a gradient does not change with its strength.** A heavier
or darker stroke gives a larger gradient in the same direction. -/
theorem direction_weight_invariant (v : E) {c : ℝ} (hc : 0 < c) :
    (‖c • v‖)⁻¹ • (c • v) = (‖v‖)⁻¹ • v := by
  rw [norm_smul, Real.norm_of_nonneg hc.le, smul_smul]
  congr 1
  field_simp
  rw [div_mul_eq_div_div, div_self hc.ne']

end Direction

section Pooling

/-- A window sum and the same window one step along differ by its two ends. -/
theorem window_sum_shift (a : ℕ → ℝ) (n : ℕ) :
    ∑ i ∈ range n, a (i + 1) - ∑ i ∈ range n, a i = a n - a 0 := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_range_sub a n

/-- **Pooling tolerates displacement.** If no sample exceeds `M` in size, the mean
over `n` samples moves by at most `2 M / n` when the pattern shifts by one. -/
theorem pool_shift_le (a : ℕ → ℝ) (n : ℕ) (hn : 0 < n) (M : ℝ) (hM : ∀ i, |a i| ≤ M) :
    |(∑ i ∈ range n, a (i + 1)) / n - (∑ i ∈ range n, a i) / n| ≤ 2 * M / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [← sub_div, window_sum_shift, abs_div, abs_of_pos hn']
  apply div_le_div_of_nonneg_right _ hn'.le
  calc |a n - a 0| ≤ |a n| + |a 0| := abs_sub _ _
    _ ≤ 2 * M := by linarith [hM n, hM 0]

end Pooling

section Examples

variable {G X K S : Type*}

/-- **One example per sign.** If the description `κ` does not change under the
transformations `act g`, and the examples `p s` have distinct descriptions, then
every transformed example matches its own sign and no other. -/
theorem one_example_per_sign (act : G → X → X) (κ : X → K) (p : S → X)
    (hinv : ∀ g x, κ (act g x) = κ x) (hsep : Function.Injective (κ ∘ p)) (g : G) (s s' : S) :
    κ (act g (p s)) = κ (p s') ↔ s = s' := by
  rw [hinv]
  exact ⟨fun h => hsep h, fun h => by rw [h]⟩

/-- **A lookup table needs every form.** A reader that can only look forms up, and
that answers for every transformed example, must store all of them: if they are
all distinct, at least `|G| * |S|`. An invariant description needs `|S|`. -/
theorem table_needs_every_form [Fintype G] [Fintype S] [DecidableEq X] (act : G → X → X)
    (p : S → X) (T : Finset X) (hT : ∀ g s, act g (p s) ∈ T)
    (hinj : Function.Injective fun gs : G × S => act gs.1 (p gs.2)) :
    Fintype.card G * Fintype.card S ≤ T.card := by
  have h := Finset.card_le_card_of_injOn (s := (Finset.univ : Finset (G × S))) (t := T)
    (fun gs => act gs.1 (p gs.2)) (fun gs _ => hT gs.1 gs.2) (fun a _ b _ hab => hinj hab)
  simpa [Finset.card_univ, Fintype.card_prod] using h

end Examples

end IlmTheory
