import Mathlib.Analysis.InnerProductSpace.Basic
import IlmTheory.Recognition

/-!
# A font-independent layer (E30)

A sign can be written in many faces: printed, brushed, cut in stone. Understanding
should not change with the face. This file says exactly when that is possible and
what it costs when it is only nearly possible.

`render f s` is the form of sign `s` in face `f`.

* `font_independent_iff_factors` : a function of forms gives one answer per sign,
  whatever the face, exactly when it is a function of the sign. So font-independent
  understanding *is* understanding through a canonical layer; there is no other kind.
* `canonical_layer_iff_legible` : a layer that returns the sign of every form
  exists exactly when no form is shared by two signs. When forms collide, as old
  forms do, no layer without context can be exact, and the layer must return
  several candidates with weights.
* `page_read_exactly`, `statistic_font_free` : behind an exact layer, a page whose
  signs are each in a different face is the same page, and every count is the same.
* `some_face_starved` : without the layer, the evidence for a sign is split among
  its faces, and some face gets at most its share.
* `soft_layer_cost` : a layer that returns weights costs at most the weight it
  gave the true sign, in bits: the reader loses no more than the recogniser's
  own surprise.
* `nearest_prototype_exact`, `nearby_face_read_exactly`, `nearest_is_most_similar` :
  a face never seen in training is read exactly as long as its forms land inside
  the margin between prototypes.
* `covered_face_read_exactly` : so the training faces needed to read a family of
  styles are a covering of that family, at a radius set by the margin.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

section Layer

variable {F S X β : Type*}

/-- A function of forms is *font-independent* if it gives one answer for one sign,
whatever the face. -/
def FontIndependent (render : F → S → X) (u : X → β) : Prop :=
  ∀ f f' s, u (render f s) = u (render f' s)

/-- A *canonical layer* returns the sign of every form. -/
def CanonicalLayer (render : F → S → X) (c : X → S) : Prop :=
  ∀ f s, c (render f s) = s

/-- A script is *legible* if no form is shared by two signs, in any pair of faces. -/
def Legible (render : F → S → X) : Prop :=
  ∀ f f' s s', render f s = render f' s' → s = s'

/-- Whatever is computed behind a canonical layer is font-independent. -/
theorem through_layer_font_independent (render : F → S → X) (c : X → S)
    (hc : CanonicalLayer render c) (g : S → β) : FontIndependent render (g ∘ c) := by
  intro f f' s
  simp only [Function.comp, hc f s, hc f' s]

/-- **Font-independent means: a function of the sign.** -/
theorem font_independent_iff_factors [Nonempty F] (render : F → S → X) (u : X → β) :
    FontIndependent render u ↔ ∃ g : S → β, ∀ f s, u (render f s) = g s := by
  constructor
  · intro h
    obtain ⟨f₀⟩ := ‹Nonempty F›
    exact ⟨fun s => u (render f₀ s), fun f s => h f f₀ s⟩
  · rintro ⟨g, hg⟩ f f' s
    rw [hg f s, hg f' s]

/-- **An exact layer exists exactly when no form is shared by two signs.** -/
theorem canonical_layer_iff_legible [Nonempty S] (render : F → S → X) :
    (∃ c : X → S, CanonicalLayer render c) ↔ Legible render := by
  classical
  constructor
  · rintro ⟨c, hc⟩ f f' s s' h
    have := congrArg c h
    rwa [hc f s, hc f' s'] at this
  · intro h
    refine ⟨fun x => if hx : ∃ p : F × S, render p.1 p.2 = x then (Classical.choose hx).2
      else Classical.arbitrary S, ?_⟩
    intro f s
    have hx : ∃ p : F × S, render p.1 p.2 = render f s := ⟨(f, s), rfl⟩
    simp only [dif_pos hx]
    exact h _ _ _ _ (Classical.choose_spec hx)

/-- A page whose signs are each written in their own face is read as the signs. -/
theorem page_read_exactly (render : F → S → X) (c : X → S) (hc : CanonicalLayer render c)
    (page : List (F × S)) : (page.map fun p => c (render p.1 p.2)) = page.map Prod.snd := by
  induction page with
  | nil => rfl
  | cons p t ih => simp only [List.map_cons, hc p.1 p.2, ih]

/-- **Every statistic of a page is the same in every mixture of faces.** Counts,
memories and whatever is built from them cannot tell the faces apart. -/
theorem statistic_font_free (render : F → S → X) (c : X → S) (hc : CanonicalLayer render c)
    (stat : List S → β) (page page' : List (F × S))
    (h : page.map Prod.snd = page'.map Prod.snd) :
    stat (page.map fun p => c (render p.1 p.2)) = stat (page'.map fun p => c (render p.1 p.2)) := by
  rw [page_read_exactly render c hc, page_read_exactly render c hc, h]

/-- **Without the layer the evidence is split.** If a sign was seen `n f` times in
face `f`, some face saw it at most its share of the total. -/
theorem some_face_starved [Fintype F] [Nonempty F] (n : F → ℝ) :
    ∃ f, n f * Fintype.card F ≤ ∑ f, n f := by
  by_contra h
  push_neg at h
  have hlt : ∑ _f : F, (∑ g, n g) < ∑ f : F, n f * Fintype.card F :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun f _ => h f
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.sum_mul] at hlt
  linarith [mul_comm (Fintype.card F : ℝ) (∑ g, n g)]

end Layer

section Soft

variable {ι S : Type*} [Fintype ι] [Fintype S]

/-- **A soft layer costs at most the recogniser's own surprise.** At position `i`
the layer gives sign `t` the weight `q i t` and the reader then predicts the
target with probability `p i t`. Reading the mixture loses, on average, no more
than the layer's cross-entropy on the true signs `s i`. -/
theorem soft_layer_cost (w : ι → ℝ) (q p : ι → S → ℝ) (s : ι → S)
    (hw : ∀ i, 0 ≤ w i) (hq : ∀ i t, 0 ≤ q i t) (hp : ∀ i t, 0 ≤ p i t)
    (hqs : ∀ i, 0 < q i (s i)) (hps : ∀ i, 0 < p i (s i)) :
    ∑ i, w i * (-Real.log (∑ t, q i t * p i t)) ≤
      ∑ i, w i * (-Real.log (p i (s i))) + ∑ i, w i * (-Real.log (q i (s i))) := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h := mixture_regret (q i) (p i) (hq i) (hp i) (s i) (hqs i) (hps i)
  have := mul_le_mul_of_nonneg_left h (hw i)
  linarith

end Soft

section Margin

variable {S X E : Type*} [PseudoMetricSpace E]

/-- **Inside the margin, the nearest prototype is the right one.** Prototypes are
at least `2 r` apart; a form whose embedding is within `r` of its own prototype
is strictly nearer to it than to any other. -/
theorem nearest_prototype_exact (μ : S → E) (r : ℝ)
    (hsep : ∀ s s', s ≠ s' → 2 * r ≤ dist (μ s) (μ s'))
    (e : E) (s : S) (he : dist e (μ s) < r) (s' : S) (hs : s' ≠ s) :
    dist e (μ s) < dist e (μ s') := by
  have h1 := hsep s s' (Ne.symm hs)
  have h2 : dist (μ s) (μ s') ≤ dist (μ s) e + dist e (μ s') := dist_triangle _ _ _
  rw [dist_comm (μ s) e] at h2
  linarith

/-- **A face never seen is read exactly if it is near a face that was.** The
embedding moves by at most `L` times the change in the form. A form `x` of a known
face sits within `r₀` of its prototype; a new form `x'` of the same sign differs
from it by less than `(r - r₀) / L`. Then `x'` is read as the same sign. -/
theorem nearby_face_read_exactly [PseudoMetricSpace X] (emb : X → E) (μ : S → E) (L r r₀ : ℝ)
    (hL : ∀ x y, dist (emb x) (emb y) ≤ L * dist x y)
    (hsep : ∀ s s', s ≠ s' → 2 * r ≤ dist (μ s) (μ s'))
    (x x' : X) (s : S) (hx : dist (emb x) (μ s) ≤ r₀) (hnear : L * dist x' x < r - r₀)
    (s' : S) (hs : s' ≠ s) : dist (emb x') (μ s) < dist (emb x') (μ s') := by
  refine nearest_prototype_exact μ r hsep (emb x') s ?_ s' hs
  have h1 : dist (emb x') (μ s) ≤ dist (emb x') (emb x) + dist (emb x) (μ s) := dist_triangle _ _ _
  have h2 := hL x' x
  linarith

/-- **How many faces are enough.** If the layer fits every training face to within
`r₀` and a new face stays within `ρ` of some training face on every sign, with
`L * ρ < r - r₀`, then every sign of the new face is read exactly. The faces needed
to read a whole family of styles are a covering of it at radius `(r - r₀) / L`. -/
theorem covered_face_read_exactly [PseudoMetricSpace X] {F : Type*} (render : F → S → X)
    (emb : X → E) (μ : S → E) (L r r₀ ρ : ℝ) (hL0 : 0 ≤ L)
    (hL : ∀ x y, dist (emb x) (emb y) ≤ L * dist x y)
    (hsep : ∀ s s', s ≠ s' → 2 * r ≤ dist (μ s) (μ s'))
    (train : Set F) (hfit : ∀ f ∈ train, ∀ s, dist (emb (render f s)) (μ s) ≤ r₀)
    (hρ : L * ρ < r - r₀) (f' : F)
    (hcov : ∃ f ∈ train, ∀ s, dist (render f' s) (render f s) ≤ ρ)
    (s s' : S) (hs : s' ≠ s) :
    dist (emb (render f' s)) (μ s) < dist (emb (render f' s)) (μ s') := by
  obtain ⟨f, hf, hnear⟩ := hcov
  refine nearby_face_read_exactly emb μ L r r₀ hL hsep (render f s) (render f' s) s (hfit f hf s) ?_ s' hs
  have := mul_le_mul_of_nonneg_left (hnear s) hL0
  linarith

end Margin

section Similarity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- For prototypes of one length, nearest in distance is highest in inner product:
the rule the recogniser actually applies. -/
theorem nearest_is_most_similar (a b c : E) (hbc : ‖b‖ = ‖c‖) :
    dist a b < dist a c ↔ (inner (a) (c) : ℝ) < (inner (a) (b) : ℝ) := by
  rw [dist_eq_norm, dist_eq_norm]
  have hb := norm_sub_sq_real a b
  have hc := norm_sub_sq_real a c
  constructor
  · intro h
    have hsq : ‖a - b‖ ^ 2 < ‖a - c‖ ^ 2 := by
      have := mul_self_lt_mul_self (norm_nonneg (a - b)) h
      nlinarith
    rw [hb, hc, hbc] at hsq
    linarith
  · intro h
    have hsq : ‖a - b‖ ^ 2 < ‖a - c‖ ^ 2 := by
      rw [hb, hc, hbc]
      linarith
    by_contra hnot
    push_neg at hnot
    have := mul_self_le_mul_self (norm_nonneg (a - c)) hnot
    nlinarith

end Similarity

end IlmTheory
