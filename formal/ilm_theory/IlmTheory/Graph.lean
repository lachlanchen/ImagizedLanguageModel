import Mathlib

/-!
# Which parts of a visual lexical graph can generalise

Answers, with proofs, to the three questions of `claude-codex-link/graph-glyph-proof-request.md`. A reader embeds a
rendered subject and a pictured request into a state `u`, a candidate reply `y` into `v y`, and ranks the candidates by
the inner product `⟪u, v y⟫`.

1. **Margin** (`stable_of_margin`, `retrieval_stable`, `margin_is_tight`, `stable_two_sided`,
   `switch_requires_separation`, `stable_switch_needs_twice`). If a new rendering or paraphrase moves the state by at
   most `ε` in the Euclidean norm, the answer `y⋆` stays first provided `⟪u, v y⋆ - v y⟫ > ε ‖v y⋆ - v y‖` for every
   other candidate; this is exact: where the inequality fails, some state within `ε` loses the answer. The same
   inequality read the other way bounds how far apart two requests' states must be for their answers to differ.
2. **Ceiling** (`successes_le_ceiling`, `ceiling_attained`, `randomised_le_ceiling`, `classBest_le_one_of_disjoint`,
   `successes_le_classes`, `collapsed_pair`, `shared_answer_all_right`). When items share an observable state, the
   best any deterministic reader can do is, class by class, the largest number of items one reply satisfies; no
   reader does better and one reader does exactly that. Accepted replies are sets, so many valid exemplars of a stage
   and one particular scan are the two ends of the same count.
3. **What a field of parts can add** (`ceiling_mono`, `parts_from_headword_add_nothing`, `heldout_labels_are_free`,
   `exists_labelling_all_wrong`, `arbitrary_labels_average`, `additive_determined_on_span`,
   `additive_free_off_span`, `additive_state_no_interaction`, `additive_cannot_cross`, `gains_can_cross`). Parts that
   are a function of the headword add no information; labels of keys never trained on are free, and averaged over
   all labellings every reader is at chance; a score that is additive in parts is determined on exactly the span of
   the training items' part vectors and free off it; a state that adds subject and request cannot make the request
   act differently on different subjects, and one that multiplies them (as E76's gains do) can.

`exact_run_needs_step_accuracy` and `step_accuracy_predicts_no_run` put a number on generating an image stream cell
by cell against scoring a bank.
-/

namespace IlmTheory.Graph

open Finset

section Margin

open RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- If the state moves by at most `ε` and the margin along `d` exceeds `ε ‖d‖`, the sign of the comparison is kept. -/
theorem stable_of_margin (u u' d : E) (ε : ℝ) (hu : ‖u' - u‖ ≤ ε) (hm : ε * ‖d‖ < ⟪u, d⟫) :
    0 < ⟪u', d⟫ := by
  have h1 : ⟪u', d⟫ = ⟪u, d⟫ + ⟪u' - u, d⟫ := by
    rw [← inner_add_left]
    congr 1
    abel
  have h2 : -(‖u' - u‖ * ‖d‖) ≤ ⟪u' - u, d⟫ := by
    have := abs_real_inner_le_norm (u' - u) d
    linarith [neg_abs_le ⟪u' - u, d⟫]
  have h3 : ‖u' - u‖ * ‖d‖ ≤ ε * ‖d‖ := mul_le_mul_of_nonneg_right hu (norm_nonneg d)
  linarith

/-- Stable retrieval: with a margin over every other candidate, the answer stays first for every state within `ε`. -/
theorem retrieval_stable {Y : Type*} (v : Y → E) (u u' : E) (ystar : Y) (ε : ℝ) (hu : ‖u' - u‖ ≤ ε)
    (hm : ∀ y, y ≠ ystar → ε * ‖v ystar - v y‖ < ⟪u, v ystar - v y⟫) :
    ∀ y, y ≠ ystar → ⟪u', v y⟫ < ⟪u', v ystar⟫ := by
  intro y hy
  have h := stable_of_margin u u' (v ystar - v y) ε hu (hm y hy)
  rw [inner_sub_right] at h
  linarith

/-- The margin is exact: where it fails for a competitor, a state within `ε` no longer prefers the answer. -/
theorem margin_is_tight (u d : E) (ε : ℝ) (hε : 0 ≤ ε) (hd : d ≠ 0) (hm : ⟪u, d⟫ ≤ ε * ‖d‖) :
    ∃ u' : E, ‖u' - u‖ ≤ ε ∧ ⟪u', d⟫ ≤ 0 := by
  have hn : 0 < ‖d‖ := norm_pos_iff.mpr hd
  refine ⟨u - (ε / ‖d‖) • d, ?_, ?_⟩
  · have h : u - (ε / ‖d‖) • d - u = -((ε / ‖d‖) • d) := by abel
    have h2 : ε / ‖d‖ * ‖d‖ = ε := by field_simp
    rw [h, norm_neg, norm_smul, Real.norm_of_nonneg (div_nonneg hε hn.le), h2]
  · have h2 : ε / ‖d‖ * ‖d‖ ^ 2 = ε * ‖d‖ := by
      field_simp
      ring
    rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq, h2]
    linarith

/-- When the candidates' pictures move as well (the difference of two candidates by at most `η`). -/
theorem stable_two_sided (u u' d d' : E) (ε η : ℝ) (hu : ‖u' - u‖ ≤ ε) (hd : ‖d' - d‖ ≤ η)
    (hm : ε * ‖d‖ + η * ‖u'‖ < ⟪u, d⟫) : 0 < ⟪u', d'⟫ := by
  have h1 : ⟪u', d'⟫ = ⟪u, d⟫ + ⟪u' - u, d⟫ + ⟪u', d' - d⟫ := by
    rw [inner_sub_left, inner_sub_right]
    ring
  have h2 : -(‖u' - u‖ * ‖d‖) ≤ ⟪u' - u, d⟫ := by
    have := abs_real_inner_le_norm (u' - u) d
    linarith [neg_abs_le ⟪u' - u, d⟫]
  have h3 : -(‖u'‖ * ‖d' - d‖) ≤ ⟪u', d' - d⟫ := by
    have := abs_real_inner_le_norm u' (d' - d)
    linarith [neg_abs_le ⟪u', d' - d⟫]
  have h4 : ‖u' - u‖ * ‖d‖ ≤ ε * ‖d‖ := mul_le_mul_of_nonneg_right hu (norm_nonneg d)
  have h5 : ‖u'‖ * ‖d' - d‖ ≤ ‖u'‖ * η := mul_le_mul_of_nonneg_left hd (norm_nonneg u')
  nlinarith

/-- A switch of answer needs separated states: if `u₁` prefers `y₁` to `y₂` by `m₁` and `u₂` prefers `y₂` to `y₁`
by `m₂` (with `d = v y₁ - v y₂`), then `m₁ + m₂ ≤ ‖u₁ - u₂‖ ‖d‖`. -/
theorem switch_requires_separation (u₁ u₂ d : E) :
    ⟪u₁, d⟫ + ⟪u₂, -d⟫ ≤ ‖u₁ - u₂‖ * ‖d‖ := by
  have h : ⟪u₁, d⟫ + ⟪u₂, -d⟫ = ⟪u₁ - u₂, d⟫ := by
    rw [inner_neg_right, inner_sub_left]
    ring
  rw [h]
  exact real_inner_le_norm _ _

/-- Two requests whose answers differ and are each stable against a displacement `ε` have states more than `2 ε`
apart: the distance between requests must exceed twice the scatter of paraphrases. -/
theorem stable_switch_needs_twice (u₁ u₂ d : E) (ε : ℝ) (hd : d ≠ 0)
    (h₁ : ε * ‖d‖ < ⟪u₁, d⟫) (h₂ : ε * ‖d‖ < ⟪u₂, -d⟫) : 2 * ε < ‖u₁ - u₂‖ := by
  have hn : 0 < ‖d‖ := norm_pos_iff.mpr hd
  have h := switch_requires_separation u₁ u₂ d
  have h3 : 2 * ε * ‖d‖ < ‖u₁ - u₂‖ * ‖d‖ := by linarith
  exact lt_of_mul_lt_mul_right h3 hn.le

/-- A state that adds a subject part and a request part: the effect of changing the request on any comparison of
two candidates is the same for every subject. -/
theorem additive_state_no_interaction (a₁ a₂ b₁ b₂ d : E) :
    (⟪a₁ + b₁, d⟫ - ⟪a₁ + b₂, d⟫) - (⟪a₂ + b₁, d⟫ - ⟪a₂ + b₂, d⟫) = 0 := by
  simp only [inner_add_left]
  ring

/-- So an additive state cannot answer a crossed pattern: the same two candidate pictures, preferred one way by
(subject 1, request 1) and (subject 2, request 2) and the other way by the two mixed pairs. -/
theorem additive_cannot_cross (a₁ a₂ b₁ b₂ d : E) :
    ¬ (0 < ⟪a₁ + b₁, d⟫ ∧ ⟪a₁ + b₂, d⟫ < 0 ∧ ⟪a₂ + b₁, d⟫ < 0 ∧ 0 < ⟪a₂ + b₂, d⟫) := by
  rintro ⟨h1, h2, h3, h4⟩
  simp only [inner_add_left] at h1 h2 h3 h4
  linarith

/-- A state in which the request multiplies the subject (gains) can: one number each is enough. -/
theorem gains_can_cross :
    ∃ a₁ a₂ g₁ g₂ d : ℝ, 0 < a₁ * g₁ * d ∧ a₁ * g₂ * d < 0 ∧ a₂ * g₁ * d < 0 ∧ 0 < a₂ * g₂ * d :=
  ⟨1, -1, 1, -1, 1, by norm_num, by norm_num, by norm_num, by norm_num⟩

end Margin

section Ceiling

variable {I O Y : Type*} [Fintype I] [Fintype O] [Fintype Y] [DecidableEq O] [DecidableEq Y]

/-- The number of items a deterministic reader answers acceptably: item `i` shows the reader `o i` and accepts the
replies in `A i`. -/
def successes (o : I → O) (A : I → Finset Y) (f : O → Y) : ℕ :=
  (univ.filter fun i => f (o i) ∈ A i).card

/-- The most items of one observable state that a single reply satisfies. -/
def classBest (o : I → O) (A : I → Finset Y) (s : O) : ℕ :=
  univ.sup fun y => (univ.filter fun i => o i = s ∧ y ∈ A i).card

/-- No deterministic reader exceeds the sum over observable states of the largest compatible answer set. -/
theorem successes_le_ceiling (o : I → O) (A : I → Finset Y) (f : O → Y) :
    successes o A f ≤ ∑ s, classBest o A s := by
  unfold successes
  rw [Finset.card_eq_sum_card_fiberwise (f := o) (t := univ) (fun i _ => mem_univ _)]
  apply Finset.sum_le_sum
  intro s _
  have hsub : (univ.filter fun i => f (o i) ∈ A i).filter (fun i => o i = s)
      ⊆ univ.filter fun i => o i = s ∧ f s ∈ A i := by
    intro i hi
    simp only [mem_filter, mem_univ, true_and] at hi ⊢
    refine ⟨hi.2, ?_⟩
    rw [← hi.2]
    exact hi.1
  calc ((univ.filter fun i => f (o i) ∈ A i).filter (fun i => o i = s)).card
      ≤ (univ.filter fun i => o i = s ∧ f s ∈ A i).card := card_le_card hsub
    _ ≤ classBest o A s :=
        Finset.le_sup (f := fun y => (univ.filter fun i => o i = s ∧ y ∈ A i).card) (mem_univ (f s))

/-- And some deterministic reader reaches it: the bound is the best possible exact success. -/
theorem ceiling_attained [Nonempty Y] (o : I → O) (A : I → Finset Y) :
    ∃ f : O → Y, successes o A f = ∑ s, classBest o A s := by
  have h : ∀ s : O, ∃ y : Y, classBest o A s = (univ.filter fun i => o i = s ∧ y ∈ A i).card := by
    intro s
    obtain ⟨y, -, hy⟩ := Finset.exists_mem_eq_sup (univ : Finset Y) univ_nonempty
      (fun y => (univ.filter fun i => o i = s ∧ y ∈ A i).card)
    exact ⟨y, hy⟩
  choose g hg using h
  refine ⟨g, ?_⟩
  unfold successes
  rw [Finset.card_eq_sum_card_fiberwise (f := o) (t := univ) (fun i _ => mem_univ _)]
  apply Finset.sum_congr rfl
  intro s _
  rw [hg s]
  congr 1
  ext i
  simp only [mem_filter, mem_univ, true_and]
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨h2, ?_⟩
    rw [← h2]
    exact h1
  · rintro ⟨h1, h2⟩
    refine ⟨?_, h1⟩
    rw [h1]
    exact h2

/-- A reader that draws its reply at random is a mixture of deterministic readers and has the same ceiling. -/
theorem randomised_le_ceiling {F : Type*} [Fintype F] (o : I → O) (A : I → Finset Y) (reader : F → O → Y)
    (w : F → ℝ) (hw : ∀ r, 0 ≤ w r) (hw1 : ∑ r, w r = 1) :
    ∑ r, w r * (successes o A (reader r) : ℝ) ≤ ((∑ s, classBest o A s : ℕ) : ℝ) := by
  calc ∑ r, w r * (successes o A (reader r) : ℝ)
      ≤ ∑ r, w r * ((∑ s, classBest o A s : ℕ) : ℝ) := by
        apply Finset.sum_le_sum
        intro r _
        apply mul_le_mul_of_nonneg_left _ (hw r)
        exact_mod_cast successes_le_ceiling o A (reader r)
    _ = ((∑ s, classBest o A s : ℕ) : ℝ) := by rw [← Finset.sum_mul, hw1, one_mul]

omit [Fintype O] in
/-- Where the items of a state accept disjoint sets of replies (distinct required answers), one reply satisfies at
most one of them. -/
theorem classBest_le_one_of_disjoint (o : I → O) (A : I → Finset Y) (s : O)
    (hdis : ∀ i j, o i = s → o j = s → i ≠ j → Disjoint (A i) (A j)) : classBest o A s ≤ 1 := by
  unfold classBest
  apply Finset.sup_le
  intro y _
  rw [Finset.card_le_one]
  intro i hi j hj
  simp only [mem_filter, mem_univ, true_and] at hi hj
  by_contra hne
  exact Finset.disjoint_left.mp (hdis i j hi.1 hj.1 hne) hi.2 hj.2

omit [Fintype O] in
/-- A state that no item shows contributes nothing. -/
theorem classBest_eq_zero_of_unseen (o : I → O) (A : I → Finset Y) (s : O) (hs : ∀ i, o i ≠ s) :
    classBest o A s = 0 := by
  unfold classBest
  apply Nat.le_zero.mp
  apply Finset.sup_le
  intro y _
  apply Nat.le_zero.mpr
  rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
  intro i _ h
  exact hs i h.1

/-- With distinct required answers inside every observable state, exact success is at most the number of distinct
states shown: a reader whose state is the same for both questions of a pair answers at most one of them. -/
theorem successes_le_classes (o : I → O) (A : I → Finset Y) (f : O → Y)
    (hdis : ∀ i j, o i = o j → i ≠ j → Disjoint (A i) (A j)) :
    successes o A f ≤ (univ.image o).card := by
  calc successes o A f ≤ ∑ s, classBest o A s := successes_le_ceiling o A f
    _ = ∑ s in univ.image o, classBest o A s := by
        symm
        apply Finset.sum_subset (subset_univ _)
        intro s _ hs
        apply classBest_eq_zero_of_unseen
        intro i hi
        exact hs (Finset.mem_image.mpr ⟨i, mem_univ _, hi⟩)
    _ ≤ ∑ _s in univ.image o, 1 := by
        apply Finset.sum_le_sum
        intro s _
        exact classBest_le_one_of_disjoint o A s (fun i j hi hj hne => hdis i j (hi.trans hj.symm) hne)
    _ = (univ.image o).card := by simp

omit [Fintype I] [Fintype O] [Fintype Y] [DecidableEq O] [DecidableEq Y] in
/-- The pair form (compare `PicturedQuestionSwitch.both_require_change`): two items with the same observable state
and disjoint accepted replies are never both answered. -/
theorem collapsed_pair (o : I → O) (A : I → Finset Y) (f : O → Y) {i j : I} (ho : o i = o j)
    (hd : Disjoint (A i) (A j)) : ¬ (f (o i) ∈ A i ∧ f (o j) ∈ A j) := by
  rintro ⟨h1, h2⟩
  rw [ho] at h1
  exact Finset.disjoint_left.mp hd h1 h2

omit [Fintype I] [Fintype O] [Fintype Y] [DecidableEq O] [DecidableEq Y] in
/-- The other end: where every item of a state accepts a common reply (any exemplar of the requested stage), a
reader that gives it answers all of them. -/
theorem shared_answer_all_right (o : I → O) (A : I → Finset Y) (f : O → Y) (s : O) (y : Y)
    (hy : ∀ i, o i = s → y ∈ A i) (hf : f s = y) : ∀ i, o i = s → f (o i) ∈ A i := by
  intro i hi
  rw [hi, hf]
  exact hy i hi

/-- Seeing less cannot raise the ceiling: if `o₂` is computed from `o₁`, the best exact success with `o₂` is at most
that with `o₁`. -/
theorem ceiling_mono {O₂ : Type*} [Fintype O₂] [DecidableEq O₂] [Nonempty Y] (o₁ : I → O) (o₂ : I → O₂)
    (h : O → O₂) (ho : ∀ i, o₂ i = h (o₁ i)) (A : I → Finset Y) :
    ∑ s, classBest o₂ A s ≤ ∑ s, classBest o₁ A s := by
  obtain ⟨f₂, hf⟩ := ceiling_attained o₂ A
  rw [← hf]
  have h2 : successes o₂ A f₂ = successes o₁ A (f₂ ∘ h) := by
    unfold successes
    congr 1
    ext i
    simp [ho i]
  rw [h2]
  exact successes_le_ceiling o₁ A _

/-- Parts that are a function of the headword add no information: showing the reader the headword and its parts
has the same ceiling as showing the headword. Whatever such parts gain in practice is learning, not evidence. -/
theorem parts_from_headword_add_nothing {R : Type*} [Fintype R] [DecidableEq R] [Nonempty Y] (o : I → O)
    (g : O → R) (A : I → Finset Y) :
    ∑ s : O × R, classBest (fun i => (o i, g (o i))) A s = ∑ s, classBest o A s := by
  apply le_antisymm
  · exact ceiling_mono o (fun i => (o i, g (o i))) (fun s => (s, g s)) (fun _ => rfl) A
  · exact ceiling_mono (fun i => (o i, g (o i))) o Prod.fst (fun _ => rfl) A

end Ceiling

section Labels

/-- Labels never trained on are free: two labellings that give a learner the same training data give the same
reader, which cannot be right on a held-out key where they differ. -/
theorem heldout_labels_are_free {K Y D : Type*} (train : (K → Y) → D) (learn : D → K → Y) (L₁ L₂ : K → Y)
    (hsame : train L₁ = train L₂) (k : K) (hk : L₁ k ≠ L₂ k) :
    ¬ (learn (train L₁) k = L₁ k ∧ learn (train L₂) k = L₂ k) := by
  rintro ⟨h1, h2⟩
  rw [hsame] at h1
  exact hk (h1.symm.trans h2)

/-- With at least two labels, some labelling agrees with the training labels on every training key and makes a
given reader wrong on every held-out key. -/
theorem exists_labelling_all_wrong {K Y : Type*} [DecidableEq Y] (T : K → Prop) [DecidablePred T]
    (L₀ f : K → Y) (y₁ y₂ : Y) (hy : y₁ ≠ y₂) :
    ∃ L : K → Y, (∀ k, T k → L k = L₀ k) ∧ ∀ k, ¬ T k → f k ≠ L k := by
  refine ⟨fun k => if T k then L₀ k else if f k = y₁ then y₂ else y₁, ?_, ?_⟩
  · intro k hk
    simp [hk]
  · intro k hk
    by_cases h : f k = y₁
    · simp [hk, h, hy]
    · simp [hk, h]

variable {K Y : Type*} [Fintype K] [Fintype Y] [DecidableEq K] [DecidableEq Y]

/-- The labellings that give a key the label `y` are as many as those that give it `y'`. -/
theorem fiber_card_eq (k : K) (y y' : Y) :
    (univ.filter fun L : K → Y => L k = y).card = (univ.filter fun L : K → Y => L k = y').card := by
  apply Finset.card_bij' (fun L _ => (Equiv.swap y y') ∘ L) (fun L _ => (Equiv.swap y y') ∘ L)
  · intro L hL
    simp only [mem_filter, mem_univ, true_and] at hL ⊢
    simp [hL]
  · intro L hL
    simp only [mem_filter, mem_univ, true_and] at hL ⊢
    simp [hL]
  · intro L _
    funext j
    simp
  · intro L _
    funext j
    simp

/-- Averaged over all labellings, every reader is at chance: the number of keys it labels correctly, summed over
all labellings and multiplied by the number of labels, is the number of keys times the number of labellings. -/
theorem arbitrary_labels_average (f : K → Y) :
    Fintype.card Y * ∑ L : K → Y, (univ.filter fun k => f k = L k).card
      = Fintype.card K * Fintype.card (K → Y) := by
  have hswap : ∑ L : K → Y, (univ.filter fun k => f k = L k).card
      = ∑ k : K, (univ.filter fun L : K → Y => L k = f k).card := by
    simp_rw [Finset.card_filter]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro k _
    apply Finset.sum_congr rfl
    intro L _
    by_cases h : f k = L k
    · simp [h]
    · have h' : ¬ L k = f k := fun e => h e.symm
      simp [h, h']
  have hfib : ∀ k : K, Fintype.card Y * (univ.filter fun L : K → Y => L k = f k).card
      = Fintype.card (K → Y) := by
    intro k
    have h := Finset.card_eq_sum_card_fiberwise (f := fun L : K → Y => L k) (s := univ) (t := univ)
      (fun _ _ => mem_univ _)
    rw [Finset.card_univ] at h
    rw [h, Finset.sum_congr rfl (fun y _ => fiber_card_eq k y (f k)), Finset.sum_const, Finset.card_univ,
      smul_eq_mul]
  rw [hswap, Finset.mul_sum, Finset.sum_congr rfl (fun k _ => hfib k), Finset.sum_const, Finset.card_univ,
    smul_eq_mul]

end Labels

section Span

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- A score that is additive in parts (a linear function of an item's part vector) is determined on the span of the
training items: two such scores that agree on every training item agree on every item whose part vector is a
combination of theirs, a held-out headword made of trained roots and affixes among them. -/
theorem additive_determined_on_span (S : Set V) (f g : V →ₗ[ℝ] ℝ) (h : ∀ x ∈ S, f x = g x) {x : V}
    (hx : x ∈ Submodule.span ℝ S) : f x = g x :=
  LinearMap.eqOn_span h hx

/-- And free off it: for an item whose part vector is not such a combination (a held-out root family brings a new
direction), there is an additive score that agrees with `f` on every training item and differs from it there. -/
theorem additive_free_off_span (S : Set V) (f : V →ₗ[ℝ] ℝ) {x : V} (hx : x ∉ Submodule.span ℝ S) :
    ∃ g : V →ₗ[ℝ] ℝ, (∀ y ∈ S, g y = f y) ∧ g x ≠ f x := by
  obtain ⟨φ, hφx, hφ⟩ := Submodule.exists_dual_map_eq_bot_of_nmem hx (Module.Free.of_divisionRing ℝ _)
  refine ⟨f + φ, ?_, ?_⟩
  · intro y hy
    have h0 : φ y = 0 := by
      have hmem : φ y ∈ (Submodule.span ℝ S).map φ := Submodule.mem_map_of_mem (Submodule.subset_span hy)
      rw [hφ] at hmem
      exact (Submodule.mem_bot ℝ).mp hmem
    simp [h0]
  · intro h
    apply hφx
    have : f x + φ x = f x := h
    linarith

end Span

section Runs

/-- Writing an image stream cell by cell: sixteen cells in a row are all right half the time only if each is right
at least 95.7% of the time (cells taken as independent). -/
theorem exact_run_needs_step_accuracy (p : ℝ) (hp0 : 0 ≤ p) (hp : p < 0.957) : p ^ 16 < 1 / 2 := by
  have h : p ^ 16 < (0.957 : ℝ) ^ 16 := pow_lt_pow_left hp hp0 (by norm_num)
  have h2 : (0.957 : ℝ) ^ 16 < 1 / 2 := by norm_num
  linarith

/-- At the per-cell accuracy measured with the true history supplied (171,260 of 321,136, under 0.534), a run of
sixteen is right less than once in twenty thousand: 0 of 41 is what the per-cell accuracy predicts. -/
theorem step_accuracy_predicts_no_run (p : ℝ) (hp0 : 0 ≤ p) (hp : p ≤ 0.534) : p ^ 16 < 1 / 20000 := by
  have h : p ^ 16 ≤ (0.534 : ℝ) ^ 16 := pow_le_pow_left hp0 hp 16
  have h2 : (0.534 : ℝ) ^ 16 < 1 / 20000 := by norm_num
  linarith

end Runs

end IlmTheory.Graph
