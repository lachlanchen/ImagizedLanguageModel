import Mathlib
import IlmTheory.Attention

/-!
# From a pictured request to a complete reply

A writer is shown a question and a page of evidence as images and has to return an answer that says what was asked,
says nothing the page does not support, and stops. Answers to the questions of
`claude-codex-link/product-direction.md`.

1. **Three places to fail** (`chain_lower`, `chain_upper`). Locating what is asked, binding it to the page's rows
   and emitting the reply: the three error counts bound the successes from below, and locating bounds them from
   above up to pages on which the wrong field holds the same value.
2. **How much error a located span tolerates** (`mask_error_moves_state`, `mask_error_keeps_row`). A span is a
   mask over the places of the question; a wrong mask moves the request's state by at most `B` times the masks'
   distance, so the chosen row is kept while that is below the margin.
3. **A second look at the source** (`nearest_of_close`, `copy_exact_of_weight`, `symmetric_consultation_blind`,
   `symmetric_consultation_at_most_one`). A fact is copied exactly, whatever the other rows hold, when the weight on
   its row at the step that writes it is high enough against the separation of the cells; a consultation that weighs
   two rows equally cannot say which fact stood in which.
4. **Values are not a reading** (`values_perm`, `bag_credit_blind`, `both_copied_wrong_reading`). Two replies can
   copy the same values and state different things; any credit computed from the values alone cannot tell them
   apart.
5. **A target the page supports, and when to stop** (`correct`, `paraphrase_same_verdict`,
   `unsupported_is_absorbing`, `must_stop_when_exhausted`, `complete_extension`, `supported_target_shared`,
   `continue_iff_threshold`, `expected_unsupported_le`). A reply is right when it states all that is asked and only
   what the page supports. Statements once made are not unmade; when the page is exhausted every new statement is
   unsupported; replies that state the same things get the same verdict, so items that show one page and ask one
   thing accept the same replies however their reference sentences differ. Continuing pays exactly when the chance
   that the next statement is supported exceeds `c / (g + c)`.
-/

namespace IlmTheory.Reply

open Finset

section Chain

open Classical

variable {I : Type*} [Fintype I]

/-- If a reply is right whenever the request was located, bound to the right rows and emitted without error, the
items that fail are among those that failed one of the three. -/
theorem chain_lower (loc bind emit ok : I → Prop) (h : ∀ i, loc i → bind i → emit i → ok i) :
    Fintype.card I ≤ (univ.filter ok).card + (univ.filter fun i => ¬ loc i).card
      + (univ.filter fun i => ¬ bind i).card + (univ.filter fun i => ¬ emit i).card := by
  have hsub : (univ : Finset I) ⊆ univ.filter ok ∪ (univ.filter fun i => ¬ loc i)
      ∪ (univ.filter fun i => ¬ bind i) ∪ (univ.filter fun i => ¬ emit i) := by
    intro i _
    simp only [mem_union, mem_filter, mem_univ, true_and]
    by_cases h1 : loc i
    · by_cases h2 : bind i
      · by_cases h3 : emit i
        · exact Or.inl (Or.inl (Or.inl (h i h1 h2 h3)))
        · exact Or.inr h3
      · exact Or.inl (Or.inr h2)
    · exact Or.inl (Or.inl (Or.inr h1))
  calc Fintype.card I = (univ : Finset I).card := Finset.card_univ.symm
    _ ≤ _ := Finset.card_le_card hsub
    _ ≤ _ := by
        refine (Finset.card_union_le _ _).trans ?_
        refine Nat.add_le_add_right ((Finset.card_union_le _ _).trans ?_) _
        exact Nat.add_le_add_right (Finset.card_union_le _ _) _

/-- If a right reply needs the request located, except on pages where the wrong field holds the same value, the
successes are at most the items located plus those pages. -/
theorem chain_upper (loc coll ok : I → Prop) (h : ∀ i, ok i → loc i ∨ coll i) :
    (univ.filter ok).card ≤ (univ.filter loc).card + (univ.filter coll).card := by
  have hsub : univ.filter ok ⊆ univ.filter loc ∪ univ.filter coll := by
    intro i hi
    simp only [mem_union, mem_filter, mem_univ, true_and] at hi ⊢
    exact h i hi
  exact (Finset.card_le_card hsub).trans (Finset.card_union_le _ _)

end Chain

section Span

open RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]

/-- A span is a mask over the places of the question. A wrong mask moves the state by at most `B` times the
distance between the masks. -/
theorem mask_error_moves_state (φ : ι → E) (B : ℝ) (hB : ∀ i, ‖φ i‖ ≤ B) (m m' : ι → ℝ) :
    ‖∑ i, m' i • φ i - ∑ i, m i • φ i‖ ≤ B * ∑ i, |m' i - m i| := by
  rw [← Finset.sum_sub_distrib]
  simp_rw [← sub_smul]
  calc ‖∑ i, (m' i - m i) • φ i‖ ≤ ∑ i, ‖(m' i - m i) • φ i‖ := norm_sum_le _ _
    _ ≤ ∑ i, |m' i - m i| * B := by
        apply Finset.sum_le_sum
        intro i _
        rw [norm_smul, Real.norm_eq_abs]
        exact mul_le_mul_of_nonneg_left (hB i) (abs_nonneg _)
    _ = B * ∑ i, |m' i - m i| := by rw [← Finset.sum_mul, mul_comm]

/-- So the row chosen with the right span is still chosen with the wrong one while the masks' distance is small
against the margin. -/
theorem mask_error_keeps_row (φ : ι → E) (B : ℝ) (hB : ∀ i, ‖φ i‖ ≤ B) (m m' : ι → ℝ) (d : E)
    (hm : B * (∑ i, |m' i - m i|) * ‖d‖ < ⟪∑ i, m i • φ i, d⟫) : 0 < ⟪∑ i, m' i • φ i, d⟫ :=
  Graph.stable_of_margin _ _ d _ (mask_error_moves_state φ B hB m m') hm

end Span

section Copy

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

omit [InnerProductSpace ℝ E] in
/-- Decoding to the nearest of separated cells: a vector within half the separation of one cell is nearer to it
than to any other. -/
theorem nearest_of_close {K : Type*} (u : K → E) (j : K) (c : E) (σ : ℝ)
    (hsep : ∀ k, k ≠ j → σ ≤ ‖u j - u k‖) (hc : ‖c - u j‖ < σ / 2) : ∀ k, k ≠ j → ‖c - u j‖ < ‖c - u k‖ := by
  intro k hk
  have h1 : ‖u j - u k‖ ≤ ‖u j - c‖ + ‖c - u k‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
  have h2 : ‖u j - c‖ = ‖c - u j‖ := norm_sub_rev _ _
  have h3 := hsep k hk
  linarith

/-- A fact is copied exactly through a consultation of the source, whatever the other rows hold, when the weight on
its row leaves less than a quarter of the cells' separation: `2 B (1 - weight) < σ / 2`. -/
theorem copy_exact_of_weight {ι K : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι] (s : ι → ℝ) (v : ι → E)
    (B : ℝ) (hB : ∀ a, ‖v a‖ ≤ B) (u : K → E) (g : ι → K) (hv : ∀ a, v a = u (g a)) (j : ι) (σ : ℝ)
    (hsep : ∀ k, k ≠ g j → σ ≤ ‖u (g j) - u k‖) (hw : 2 * B * (1 - Attention.weight s j) < σ / 2) :
    ∀ k, k ≠ g j → ‖Attention.attend s v - u (g j)‖ < ‖Attention.attend s v - u k‖ := by
  apply nearest_of_close u (g j) _ σ hsep
  have h := Attention.attend_near s v B hB j
  rw [hv j] at h
  exact lt_of_le_of_lt h hw

/-- A consultation that weighs two rows equally sees the same thing when the two facts change places. -/
theorem symmetric_consultation_blind {Y : Type*} (w : ℝ) (a b rest : E) (f : E → Y) :
    f (w • a + w • b + rest) = f (w • b + w • a + rest) := by
  rw [add_comm (w • a) (w • b)]

/-- So where the reply must differ when the facts change places, at most one of the two pages is answered. -/
theorem symmetric_consultation_at_most_one {Y : Type*} (w : ℝ) (a b rest : E) (f : E → Y) {y₁ y₂ : Y}
    (hne : y₁ ≠ y₂) : ¬ (f (w • a + w • b + rest) = y₁ ∧ f (w • b + w • a + rest) = y₂) := by
  rintro ⟨h1, h2⟩
  rw [symmetric_consultation_blind w a b rest f] at h1
  exact hne (h1.symm.trans h2)

end Copy

section Reading

variable {R V : Type*} [Fintype R]

/-- What a reply copies, without the roles it gives them. -/
def values (r : R → V) : Multiset V := (Finset.univ : Finset R).val.map r

/-- Exchanging the roles of the values leaves the values what they were. -/
theorem values_perm (r : R → V) (π : Equiv.Perm R) : values (r ∘ π) = values r := by
  unfold values
  have h : (Finset.univ : Finset R).val.map π = (Finset.univ : Finset R).val := by
    have h1 := congrArg Finset.val (Finset.map_univ_equiv π)
    rwa [Finset.map_val] at h1
  rw [← Multiset.map_map, h]

/-- Any credit computed from the copied values alone is the same for every reading of them. -/
theorem bag_credit_blind {C : Type*} (credit : Multiset V → C) (r : R → V) (π : Equiv.Perm R) :
    credit (values (r ∘ π)) = credit (values r) := by
  rw [values_perm]

/-- Both values copied, another thing said: two readings with the same values that differ. -/
theorem both_copied_wrong_reading (a b : V) (hab : a ≠ b) :
    ∃ r r' : Fin 2 → V, values r = values r' ∧ r ≠ r' := by
  refine ⟨![a, b], ![a, b] ∘ Equiv.swap 0 1, (values_perm _ _).symm, ?_⟩
  intro h
  have h0 := congrFun h 0
  simp at h0
  exact hab h0

end Reading

section Supported

variable {F Y : Type*}

/-- A reply is right when it states all that is asked and only what the page supports. `S y` is what the reply `y`
states, `req` what is asked, `cl` what the page supports. -/
def correct (S : Y → Set F) (req cl : Set F) (y : Y) : Prop := req ⊆ S y ∧ S y ⊆ cl

/-- Replies that state the same things get the same verdict: a paraphrase is as right as its original. -/
theorem paraphrase_same_verdict (S : Y → Set F) (req cl : Set F) (y y' : Y) (h : S y = S y') :
    correct S req cl y ↔ correct S req cl y' := by
  unfold correct
  rw [h]

/-- Items that show the same page and ask the same thing accept the same replies, however their reference sentences
differ: under this target nothing is unavoidably missed. -/
theorem supported_target_shared {I O : Type*} (S : Y → Set F) (req cl : I → Set F) (o : I → O)
    (hreq : ∀ i j, o i = o j → req i = req j) (hcl : ∀ i j, o i = o j → cl i = cl j) (i j : I) (h : o i = o j)
    (y : Y) : correct S (req i) (cl i) y ↔ correct S (req j) (cl j) y := by
  rw [hreq i j h, hcl i j h]

variable {T : Type*}

/-- Statements once made are not unmade: a reply that has said something unsupported stays wrong however it
continues. -/
theorem unsupported_is_absorbing (S : List T → Set F) (hmono : ∀ y z, S y ⊆ S (y ++ z)) (cl : Set F)
    (y z : List T) (hy : ¬ S y ⊆ cl) : ¬ S (y ++ z) ⊆ cl :=
  fun h => hy ((hmono y z).trans h)

/-- When everything the page supports has been stated, any continuation that states something new is unsupported:
the writer has to stop. -/
theorem must_stop_when_exhausted (S : List T → Set F) (cl : Set F) (y z : List T) (hfull : cl ⊆ S y)
    (hnew : ¬ S (y ++ z) ⊆ S y) : ¬ S (y ++ z) ⊆ cl :=
  fun h => hnew (h.trans hfull)

/-- Past a complete reply a continuation can only lose: it stays right exactly when what it adds is supported. -/
theorem complete_extension (S : List T → Set F) (hmono : ∀ y z, S y ⊆ S (y ++ z)) (req cl : Set F)
    (y z : List T) (hc : correct S req cl y) : correct S req cl (y ++ z) ↔ S (y ++ z) ⊆ cl :=
  ⟨fun h => h.2, fun h => ⟨hc.1.trans (hmono y z), h⟩⟩

/-- Continuing with a statement that is supported with chance `s`, worth `g` if supported and costing `c` if not,
pays exactly when `s` exceeds `c / (g + c)`. -/
theorem continue_iff_threshold (s g c : ℝ) (hg : 0 < g) (hc : 0 < c) :
    0 < s * g - (1 - s) * c ↔ c / (g + c) < s := by
  have hgc : 0 < g + c := by linarith
  rw [div_lt_iff hgc]
  constructor <;> intro h <;> nlinarith

/-- A writer that continues only when the chance of support is at least `τ` makes, in expectation, at most
`n (1 - τ)` unsupported statements in `n` continuations. -/
theorem expected_unsupported_le {n : ℕ} (s : Fin n → ℝ) (τ : ℝ) (h : ∀ k, τ ≤ s k) :
    ∑ k, (1 - s k) ≤ n * (1 - τ) := by
  calc ∑ k, (1 - s k) ≤ ∑ _k : Fin n, (1 - τ) := Finset.sum_le_sum fun k _ => by linarith [h k]
    _ = n * (1 - τ) := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

end Supported

end IlmTheory.Reply
