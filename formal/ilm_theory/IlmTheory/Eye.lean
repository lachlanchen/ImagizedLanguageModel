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
* `shape_and_pose_lose_nothing` : the frame discards the pose; kept beside the
  shape, nothing is lost.
* `pooled_right_above_threshold`, `pooled_right_by_majority` : a reader that adds
  up the evidence of all occurrences of a form reads it rightly once enough of
  their contexts are read rightly; below that share pooling can fail (E24), above
  it pooling corrects the occurrences that single reading gets wrong (E41).
* `pooled_posterior`, `naive_pooling_overcounts` : the evidence one occurrence
  gives about a form's sign is the ratio of the sign's probability in that context
  to its base rate; adding up the probabilities themselves counts the base rate
  once per occurrence and hands frequent signs every common form (E41, E42).
* `page_rate_log_ratio_nonpos` : with the base rate measured as the reader's own
  average on the page, a sign's log-ratios over the page add up to at most zero,
  so no sign gains merely by being over-predicted (E45).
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

section Adaptation

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Nothing is lost by the frame if the pose is kept.** If a form is its
canonical shape put back in its pose, then shape and pose together determine the form. -/
theorem shape_and_pose_lose_nothing {G X : Type*} (act : G → X → X) (shape : X → X) (pose : X → G)
    (hdec : ∀ x, act (pose x) (shape x) = x) : Function.Injective fun x => (shape x, pose x) := by
  intro x y h
  have h1 : shape x = shape y := congrArg Prod.fst h
  have h2 : pose x = pose y := congrArg Prod.snd h
  rw [← hdec x, ← hdec y, h1, h2]

/-- **Getting used to a page: a threshold.** A form occurs at the positions `i`,
and `m i` is the evidence at `i` for its true sign over a rival. Where the
context was read rightly (`G`) the evidence is at least `a`; elsewhere it may be
against the truth, by at most `b`. If the bad occurrences times `b` are outweighed
by the good ones times `a`, the evidence added over the page favours the true
sign, although every badly read occurrence taken alone may not. -/
theorem pooled_right_above_threshold (m : ι → ℝ) (G : Finset ι) (a b : ℝ)
    (hgood : ∀ i ∈ G, a ≤ m i) (hbad : ∀ i ∈ Gᶜ, -b ≤ m i)
    (hshare : (Gᶜ.card : ℝ) * b < (G.card : ℝ) * a) : 0 < ∑ i, m i := by
  rw [← Finset.sum_add_sum_compl G m]
  have h1 : (G.card : ℝ) * a ≤ ∑ i ∈ G, m i := by
    have := Finset.sum_le_sum hgood
    rwa [Finset.sum_const, nsmul_eq_mul] at this
  have h2 : -((Gᶜ.card : ℝ) * b) ≤ ∑ i ∈ Gᶜ, m i := by
    have := Finset.sum_le_sum hbad
    rw [Finset.sum_const, nsmul_eq_mul] at this
    linarith
  linarith

/-- With equal stakes (`a = b`) the threshold is a majority: pooling is right as
soon as more than half of a form's occurrences have a rightly read context. -/
theorem pooled_right_by_majority (m : ι → ℝ) (G : Finset ι) (a : ℝ) (ha : 0 < a)
    (hgood : ∀ i ∈ G, a ≤ m i) (hbad : ∀ i ∈ Gᶜ, -a ≤ m i) (hmaj : Gᶜ.card < G.card) :
    0 < ∑ i, m i := by
  refine pooled_right_above_threshold m G a a hgood hbad ?_
  have : (Gᶜ.card : ℝ) < G.card := by exact_mod_cast hmaj
  exact mul_lt_mul_of_pos_right this ha

/-- **The evidence of one occurrence is a ratio.** A form's sign `c` has base rate
`prior c`; occurrence `i` has context likelihood `L i c` and total `Z i`, so that
`q i c = L i c * prior c / Z i` is the sign's probability in that context. Then the
joint weight `prior c * ∏ L i c` equals a constant times
`prior c * ∏ (q i c / prior c)`: the base rate enters once and each occurrence
contributes the ratio of the probability in context to the base rate. -/
theorem pooled_posterior {C : Type*} (prior : C → ℝ) (L q : ι → C → ℝ) (Z : ι → ℝ)
    (hprior : ∀ c, 0 < prior c) (hZ : ∀ i, Z i ≠ 0)
    (hq : ∀ i c, q i c = L i c * prior c / Z i) (c : C) :
    prior c * ∏ i, L i c = (∏ i, Z i) * (prior c * ∏ i, (q i c / prior c)) := by
  have hZp : ∏ i, Z i ≠ 0 := Finset.prod_ne_zero_iff.mpr fun i _ => hZ i
  have h : ∀ i, q i c / prior c = L i c / Z i := fun i => by
    rw [hq, div_div, mul_div_mul_right _ _ (hprior c).ne']
  simp_rw [h]
  rw [Finset.prod_div_distrib]
  field_simp

/-- **Adding up probabilities in context counts the base rate once per
occurrence.** The product of the in-context probabilities is the joint weight
times `prior c ^ (n - 1)`, here written with `n` and one factor moved: a frequent
sign gains a factor of its base rate at every occurrence, whatever its shape. -/
theorem naive_pooling_overcounts {C : Type*} (prior : C → ℝ) (L q : ι → C → ℝ) (Z : ι → ℝ)
    (hq : ∀ i c, q i c = L i c * prior c / Z i) (c : C) :
    ∏ i, q i c = prior c ^ Fintype.card ι * (∏ i, L i c) / ∏ i, Z i := by
  simp_rw [hq]
  rw [Finset.prod_div_distrib, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ]
  ring

/-- **Measured on the page, no sign earns evidence on average.** Let `p i` be the
reader's probability of one sign at each position `i` of a page and let its base
rate be their mean. Then the log-ratios of `p i` to that mean add up to at most
zero: a sign gains only at the places that call for it more than the page does in
general. A base rate taken from elsewhere has no such guarantee, and a sign the
reader over-predicts everywhere would gain at every occurrence of any form (E45). -/
theorem page_rate_log_ratio_nonpos [Nonempty ι] (p : ι → ℝ) (hp : ∀ i, 0 < p i) :
    ∑ i, Real.log (p i / ((∑ j, p j) / Fintype.card ι)) ≤ 0 := by
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hs : 0 < ∑ j, p j := Finset.sum_pos (fun i _ => hp i) Finset.univ_nonempty
  have hr : 0 < (∑ j, p j) / Fintype.card ι := div_pos hs hn
  calc ∑ i, Real.log (p i / ((∑ j, p j) / Fintype.card ι))
      ≤ ∑ i, (p i / ((∑ j, p j) / Fintype.card ι) - 1) :=
        Finset.sum_le_sum fun i _ => Real.log_le_sub_one_of_pos (div_pos (hp i) hr)
    _ = 0 := by
        rw [Finset.sum_sub_distrib, ← Finset.sum_div, Finset.sum_const, Finset.card_univ,
          nsmul_eq_mul, mul_one]
        field_simp

end Adaptation

end IlmTheory
