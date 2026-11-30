/-
The page decides.

After a first reading, every distinct form on a page is given the sign that the
whole page supports. These are the facts behind the rule of experiment E49:

* what stands after a sign is evidence about it just as what stands before is, and
  the two multiply (`both_sides_posterior`, `both_sides_ratio`);
* a phrase the page repeats is counted once: with each occurrence weighted by one
  over the number of occurrences of its context, the sum over occurrences is the sum
  over distinct contexts (`once_per_context`);
* however far the eye is from the right sign, enough distinct contexts bring it
  back, and a small bias in the reader's memory cannot overturn the eye until there
  are many (`contexts_overcome_shape`, `small_bias_keeps_the_eye`);
* when two forms claim one sign, giving it to the surer one is the better of the two
  ways (`surer_form_keeps_the_sign`);
* a round is kept only if the page as read becomes more probable, so the reading
  never gets less probable than the first (`kept_rounds_never_lower`).
-/
import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

namespace IlmTheory.PageDecides

open Finset

section BothSides

variable {L C R : Type*} [Fintype C] [Fintype R]

-- `P l c r`: how often the text `l`, then the sign `c`, then the text `r` occurs.
variable (P : L → C → R → ℝ)

/-- The sign given what stands before it. -/
noncomputable def left (l : L) (c : C) : ℝ := (∑ r, P l c r) / ∑ c', ∑ r, P l c' r

/-- What stands after, given what stands before and the sign. -/
noncomputable def right (l : L) (c : C) (r : R) : ℝ := P l c r / ∑ r', P l c r'

/-- The two factors multiply back to the joint share. -/
theorem left_mul_right (hP : ∀ l c r, 0 < P l c r) [Nonempty R] (l : L) (c : C) (r : R) :
    left P l c * right P l c r = P l c r / ∑ c', ∑ r', P l c' r' := by
  unfold left right
  have h : 0 < ∑ r', P l c r' := Finset.sum_pos (fun r' _ => hP l c r') Finset.univ_nonempty
  rw [div_mul_div_comm, mul_comm (∑ r', P l c r') (P l c r), mul_div_mul_right _ _ h.ne']

/-- **Both sides.** The probability of a sign given the text on both sides is the
product of its probability given what stands before and the probability of what
stands after, made to sum to one. Using only what stands before leaves the second
factor out. -/
theorem both_sides_posterior (hP : ∀ l c r, 0 < P l c r) [Nonempty R] [Nonempty C]
    (l : L) (c : C) (r : R) :
    P l c r / ∑ c', P l c' r
      = left P l c * right P l c r / ∑ c', left P l c' * right P l c' r := by
  have hz : 0 < ∑ c', ∑ r', P l c' r' :=
    Finset.sum_pos (fun c' _ => Finset.sum_pos (fun r' _ => hP l c' r') Finset.univ_nonempty)
      Finset.univ_nonempty
  have hs : 0 < ∑ c', P l c' r := Finset.sum_pos (fun c' _ => hP l c' r) Finset.univ_nonempty
  simp only [left_mul_right P hP]
  rw [← Finset.sum_div]
  field_simp

/-- For two signs, the odds given both sides are the odds given what stands before
times the ratio of how well each explains what stands after. -/
theorem both_sides_ratio (hP : ∀ l c r, 0 < P l c r) [Nonempty R] (l : L) (c c' : C) (r : R) :
    P l c r / P l c' r = (left P l c / left P l c') * (right P l c r / right P l c' r) := by
  have hz : 0 < ∑ a, ∑ r', P l a r' :=
    Finset.sum_pos (fun a _ => Finset.sum_pos (fun r' _ => hP l a r') Finset.univ_nonempty)
      ⟨c, Finset.mem_univ c⟩
  have h1 : 0 < ∑ r', P l c r' := Finset.sum_pos (fun r' _ => hP l c r') Finset.univ_nonempty
  have h2 : 0 < ∑ r', P l c' r' := Finset.sum_pos (fun r' _ => hP l c' r') Finset.univ_nonempty
  have h3 := hP l c' r
  unfold left right
  field_simp
  ring

end BothSides

section Once

variable {ι κ : Type*} [DecidableEq κ]

/-- **A repeated phrase counts once.** Weight each occurrence by one over the number
of occurrences that have the same context. Then the sum over occurrences of anything
that depends on the context alone is its sum over the distinct contexts. -/
theorem once_per_context (s : Finset ι) (ctx : ι → κ) (g : κ → ℝ) :
    ∑ t in s, g (ctx t) / ((s.filter (fun u => ctx u = ctx t)).card : ℝ)
      = ∑ y in s.image ctx, g y := by
  rw [← Finset.sum_fiberwise_of_maps_to (g := ctx) (t := s.image ctx)
    (fun x hx => Finset.mem_image_of_mem ctx hx)]
  refine Finset.sum_congr rfl (fun y hy => ?_)
  obtain ⟨x, hx, rfl⟩ := Finset.mem_image.mp hy
  have hne : (s.filter (fun u => ctx u = ctx x)).Nonempty :=
    ⟨x, Finset.mem_filter.mpr ⟨hx, rfl⟩⟩
  have hc : ((s.filter (fun u => ctx u = ctx x)).card : ℝ) ≠ 0 := by
    exact_mod_cast hne.card_pos.ne'
  have : ∀ t ∈ s.filter (fun u => ctx u = ctx x),
      g (ctx t) / ((s.filter (fun u => ctx u = ctx t)).card : ℝ)
        = g (ctx x) / ((s.filter (fun u => ctx u = ctx x)).card : ℝ) := by
    intro t ht
    rw [(Finset.mem_filter.mp ht).2]
  rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul]
  field_simp

/-- So a bias of at most `b` in the reader's memory for each context adds at most `b`
times the number of distinct contexts, however often the page repeats them. -/
theorem once_bounds_bias (s : Finset ι) (ctx : ι → κ) (g : κ → ℝ) (b : ℝ)
    (hg : ∀ y, g y ≤ b) :
    ∑ t in s, g (ctx t) / ((s.filter (fun u => ctx u = ctx t)).card : ℝ)
      ≤ (s.image ctx).card * b := by
  rw [once_per_context]
  calc ∑ y in s.image ctx, g y ≤ ∑ _y in s.image ctx, b := Finset.sum_le_sum (fun y _ => hg y)
    _ = (s.image ctx).card * b := by rw [Finset.sum_const, nsmul_eq_mul]

end Once

section Enough

variable {κ : Type*}

/-- **A form the eye does not know.** Let the eye prefer a wrong sign by `G`, and let
every distinct context favour the right sign by at least `d`. With more than `G / d`
distinct contexts the right sign has the greater evidence. -/
theorem contexts_overcome_shape (T : Finset κ) (right wrong : κ → ℝ) (sr sw G d : ℝ)
    (hG : sw - sr ≤ G) (hd : ∀ y ∈ T, d ≤ right y - wrong y) (hn : G < T.card * d) :
    sw + ∑ y in T, wrong y < sr + ∑ y in T, right y := by
  have h : (T.card : ℝ) * d ≤ ∑ y in T, (right y - wrong y) := by
    calc (T.card : ℝ) * d = ∑ _y in T, d := by rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ y in T, (right y - wrong y) := Finset.sum_le_sum hd
  rw [Finset.sum_sub_distrib] at h
  linarith

/-- **A small bias does not overturn the eye.** If the eye prefers its sign by `G`
and each distinct context favours another sign by at most `b`, the eye's sign keeps
the greater evidence as long as the page has fewer than `G / b` distinct contexts. -/
theorem small_bias_keeps_the_eye (T : Finset κ) (eye other : κ → ℝ) (se so G b : ℝ)
    (hG : G ≤ se - so) (hb : ∀ y ∈ T, other y - eye y ≤ b) (hn : T.card * b < G) :
    so + ∑ y in T, other y < se + ∑ y in T, eye y := by
  have h : ∑ y in T, (other y - eye y) ≤ (T.card : ℝ) * b := by
    calc ∑ y in T, (other y - eye y) ≤ ∑ _y in T, b := Finset.sum_le_sum hb
      _ = (T.card : ℝ) * b := by rw [Finset.sum_const, nsmul_eq_mul]
  rw [Finset.sum_sub_distrib] at h
  linarith

end Enough

/-- **What context cannot tell apart.** If two signs are equally likely in every
context that occurs on the page, the contexts give them the same evidence, however
many there are: the choice between them rests on shape alone. (Digits standing in
the same places are the case met in practice.) -/
theorem same_contexts_same_evidence {κ : Type*} (T : Finset κ) (a b : κ → ℝ) (sa sb : ℝ)
    (h : ∀ y ∈ T, a y = b y) :
    (sa + ∑ y in T, a y) - (sb + ∑ y in T, b y) = sa - sb := by
  rw [Finset.sum_congr rfl h]
  ring

/-- **How many occurrences a form needs.** If each distinct context favours the right
sign by at least `d > 0` and the eye prefers a wrong sign by at most `G`, any number
of distinct contexts above `G / d` is enough. -/
theorem enough_contexts (G d : ℝ) (hd : 0 < d) (n : ℕ) (hn : G / d < n) : G < n * d := by
  have := (div_lt_iff hd).mp hn
  linarith

/-- **Each new occurrence helps by a factor.** Suppose each of a form's occurrences
fails to settle its sign with a chance at most `ρ`, independently, so that the chance
that none does is the product of those chances. That product is at most `ρ ^ k` for
`k` occurrences: the share of forms left unread falls geometrically with the number
of times they occur. (The measured shares after E51 are 47%, 33%, 19%, 9%.) -/
theorem unread_decays_geometrically {κ : Type*} (T : Finset κ) (fail : κ → ℝ) (ρ : ℝ)
    (h0 : ∀ y ∈ T, 0 ≤ fail y) (h1 : ∀ y ∈ T, fail y ≤ ρ) :
    ∏ y in T, fail y ≤ ρ ^ T.card := by
  calc ∏ y in T, fail y ≤ ∏ _y in T, ρ := Finset.prod_le_prod h0 h1
    _ = ρ ^ T.card := by rw [Finset.prod_const]

/-- **The surest first.** Let the evidence the reader measures for each sign differ
from the true evidence by at most `δ` (some of the contexts it used were misread). If
the measured evidence of one sign exceeds every other by more than `2 * δ`, that sign
has the greatest true evidence as well. A form with a large gap can be committed
before the rest of the page is read. -/
theorem gap_protects {ι : Type*} (measured true_ : ι → ℝ) (δ : ℝ) (i : ι)
    (h : ∀ j, |measured j - true_ j| ≤ δ) (hgap : ∀ j, j ≠ i → measured j + 2 * δ < measured i) :
    ∀ j, j ≠ i → true_ j < true_ i := by
  intro j hj
  have hj' := abs_le.mp (h j)
  have hi' := abs_le.mp (h i)
  have := hgap j hj
  linarith [hj'.1, hi'.2]

/-- **Two ways, one judge.** Keeping, of two readings, the one under which the page
is more probable gives a page at least as probable as either. -/
theorem kept_is_no_less_probable {X : Type*} (J : X → ℝ) (a b : X) :
    J a ≤ J (if J a < J b then b else a) ∧ J b ≤ J (if J a < J b then b else a) := by
  split_ifs with h
  · exact ⟨h.le, le_refl _⟩
  · exact ⟨le_refl _, not_lt.mp h⟩

/-- **One sign per form.** Two forms want the same sign. The first has evidence `a₁`
for it and `a₂` for its next choice, the second `b₁` and `b₂`. Letting the form with
the larger gap keep the sign gives the larger total. -/
theorem surer_form_keeps_the_sign (a₁ a₂ b₁ b₂ : ℝ) (h : b₁ - b₂ ≤ a₁ - a₂) :
    a₂ + b₁ ≤ a₁ + b₂ := by linarith

section Veto

variable {X : Type*}

/-- One round with the check: the new reading is kept only if the page as read
becomes more probable. -/
noncomputable def kept (J : X → ℝ) (step : X → X) (x : X) : X :=
  if J x < J (step x) then step x else x

/-- The reading after `k` rounds. -/
noncomputable def after (J : X → ℝ) (step : X → X) (x : X) : ℕ → X
  | 0 => x
  | k + 1 => kept J step (after J step x k)

theorem kept_not_lower (J : X → ℝ) (step : X → X) (x : X) : J x ≤ J (kept J step x) := by
  unfold kept
  split_ifs with h
  · exact h.le
  · exact le_refl _

/-- **The check.** Whatever the rule proposes, the page as read is never less
probable after any number of rounds than at the first reading. -/
theorem kept_rounds_never_lower (J : X → ℝ) (step : X → X) (x : X) (k : ℕ) :
    J x ≤ J (after J step x k) := by
  induction k with
  | zero => exact le_refl _
  | succ k ih => exact ih.trans (kept_not_lower J step _)

/-- And once a round is refused the reading stays: a refused proposal changes nothing. -/
theorem refused_round_changes_nothing (J : X → ℝ) (step : X → X) (x : X)
    (h : ¬ J x < J (step x)) : kept J step x = x := by
  unfold kept
  rw [if_neg h]

end Veto

end IlmTheory.PageDecides
