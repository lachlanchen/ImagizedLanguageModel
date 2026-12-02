import Mathlib
import IlmTheory.Graph

/-!
# What a matched pair of requests measures

Two requests that share a frame and differ at a few places, each asking a different relation (the frozen sets of
`references/evidence/word_graph_requests_v1`). A reader forms a state from the request and compares candidates by
inner products with it, as in `IlmTheory.Graph`.

1. **A weighted sum over places** (`pooled`). Changing the request on a set `D` of places moves the state by at most
   `2 B` times the weight on `D` (`pooled_edit`); so an edit whose weight is small against the margin cannot change
   the answer (`edit_keeps_answer`), and an edit that does change it carries at least the margin's worth of weight
   (`switch_needs_weight`). With equal weights the margin a matched pair leaves is at most `2 B ‖d‖ |D| / n`
   (`uniform_switch_margin`), and every edit the reader is certified to ignore weighs less than the edit that changes
   the relation (`tolerated_weighs_less`): with equal weights it is strictly shorter
   (`uniform_tolerates_only_shorter`). Reading a one-word change of relation while ignoring a one-word rewording
   therefore needs unequal weights: more on the word that carries the relation.
2. **A bag of fragments** (`fragments_blind`, `fragments_at_most_one`, `same_words_other_order`,
   `uniform_pool_blind_to_order`). A state that is a sum over the request's fragments, with whatever weight each
   fragment has, is the same for two requests with the same fragments in another order, so of two such requests
   that ask different relations at most one is answered. Weights that depend on the place can tell them apart
   (`places_can_tell_order`).
3. **Two names that change places** (`exchange_moves_by_junctions`, `exchange_not_read`, `windows`,
   `scope_pair_blind_at_two`, `scope_pair_seen_at_three`). When two field names exchange places in one frame, the
   fragments that differ are those reaching from a name into its surroundings; the summed states differ by at most
   `B` times their number, so a reader whose margin exceeds that share gives both members one row. Where the
   surroundings of the two names agree as far as a run of signs reaches, nothing differs at all; one more sign of
   reach and the order is seen.
-/

namespace IlmTheory.Requests

open Finset

section Pooled

open RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι G : Type*} [Fintype ι]

/-- A request read as a weighted sum of what stands at each of its places. -/
def pooled (w : ι → ℝ) (φ : G → E) (x : ι → G) : E := ∑ i, w i • φ (x i)

variable [DecidableEq ι]

/-- Two requests that agree outside `D` have states at most `2 B` times the weight on `D` apart. -/
theorem pooled_edit (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (φ : G → E) (B : ℝ) (hB : ∀ g, ‖φ g‖ ≤ B)
    (x x' : ι → G) (D : Finset ι) (h : ∀ i, i ∉ D → x i = x' i) :
    ‖pooled w φ x' - pooled w φ x‖ ≤ 2 * B * ∑ i ∈ D, w i := by
  unfold pooled
  rw [← Finset.sum_sub_distrib]
  have h0 : ∀ i, w i • φ (x' i) - w i • φ (x i) = if i ∈ D then w i • (φ (x' i) - φ (x i)) else 0 := by
    intro i
    by_cases hi : i ∈ D
    · simp [hi, smul_sub]
    · simp [hi, h i hi]
  simp_rw [h0]
  rw [Finset.sum_ite_mem, Finset.univ_inter]
  calc ‖∑ i ∈ D, w i • (φ (x' i) - φ (x i))‖
      ≤ ∑ i ∈ D, ‖w i • (φ (x' i) - φ (x i))‖ := norm_sum_le _ _
    _ ≤ ∑ i ∈ D, w i * (2 * B) := by
        apply Finset.sum_le_sum
        intro i _
        rw [norm_smul, Real.norm_of_nonneg (hw i)]
        apply mul_le_mul_of_nonneg_left _ (hw i)
        calc ‖φ (x' i) - φ (x i)‖ ≤ ‖φ (x' i)‖ + ‖φ (x i)‖ := norm_sub_le _ _
          _ ≤ B + B := add_le_add (hB _) (hB _)
          _ = 2 * B := by ring
    _ = 2 * B * ∑ i ∈ D, w i := by
        rw [← Finset.sum_mul]
        ring

/-- An edit whose weight is small against the margin leaves the comparison as it was. -/
theorem edit_keeps_answer (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (φ : G → E) (B : ℝ) (hB : ∀ g, ‖φ g‖ ≤ B)
    (x x' : ι → G) (D : Finset ι) (h : ∀ i, i ∉ D → x i = x' i) (d : E)
    (hm : 2 * B * (∑ i ∈ D, w i) * ‖d‖ < ⟪pooled w φ x, d⟫) : 0 < ⟪pooled w φ x', d⟫ :=
  Graph.stable_of_margin _ _ d _ (pooled_edit w hw φ B hB x x' D h) hm

/-- An edit that changes the answer carries at least the margin's worth of weight. -/
theorem switch_needs_weight (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (φ : G → E) (B : ℝ) (hB : ∀ g, ‖φ g‖ ≤ B)
    (x x' : ι → G) (D : Finset ι) (h : ∀ i, i ∉ D → x i = x' i) (d : E)
    (hflip : ⟪pooled w φ x', d⟫ ≤ 0) : ⟪pooled w φ x, d⟫ ≤ 2 * B * (∑ i ∈ D, w i) * ‖d‖ := by
  by_contra hc
  push_neg at hc
  exact absurd (edit_keeps_answer w hw φ B hB x x' D h d hc) (not_lt.mpr hflip)

/-- With equal weights on `n` places, a pair that differs at `|D|` places and is answered differently leaves a
margin of at most `2 B ‖d‖ |D| / n`: it shrinks with the length of the request. -/
theorem uniform_switch_margin (φ : G → E) (B : ℝ) (hB : ∀ g, ‖φ g‖ ≤ B) (x x' : ι → G) (D : Finset ι)
    (h : ∀ i, i ∉ D → x i = x' i) (d : E)
    (hflip : ⟪pooled (fun _ : ι => (1 : ℝ) / Fintype.card ι) φ x', d⟫ ≤ 0) :
    ⟪pooled (fun _ : ι => (1 : ℝ) / Fintype.card ι) φ x, d⟫ ≤ 2 * B * ((D.card : ℝ) / Fintype.card ι) * ‖d‖ := by
  have hpos : ∀ _ : ι, (0 : ℝ) ≤ 1 / Fintype.card ι := fun _ => by positivity
  have h1 := switch_needs_weight (fun _ : ι => (1 : ℝ) / Fintype.card ι) hpos φ B hB x x' D h d hflip
  have hs : ∑ _i ∈ D, (1 : ℝ) / Fintype.card ι = (D.card : ℝ) / Fintype.card ι := by
    rw [Finset.sum_const, nsmul_eq_mul]
    ring
  rw [hs] at h1
  exact h1

/-- The dilemma. If the edit on `D` changes the answer and the reader is certified to ignore the edit on `D'`,
then `D'` weighs less than `D`. -/
theorem tolerated_weighs_less (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (φ : G → E) (B : ℝ) (hB : ∀ g, ‖φ g‖ ≤ B)
    (x x' : ι → G) (D D' : Finset ι) (h : ∀ i, i ∉ D → x i = x' i) (d : E) (hBd : 0 < B * ‖d‖)
    (hflip : ⟪pooled w φ x', d⟫ ≤ 0) (hcert : 2 * B * (∑ i ∈ D', w i) * ‖d‖ < ⟪pooled w φ x, d⟫) :
    ∑ i ∈ D', w i < ∑ i ∈ D, w i := by
  have h1 := switch_needs_weight w hw φ B hB x x' D h d hflip
  by_contra hc
  push_neg at hc
  have h3 := mul_le_mul_of_nonneg_left hc (by linarith : (0 : ℝ) ≤ 2 * (B * ‖d‖))
  nlinarith

/-- With equal weights, an edit the reader is certified to ignore is strictly shorter than the edit that changes
the relation: a reader that pools its places equally cannot both read a one-word change of relation and be
certified against a one-word rewording. -/
theorem uniform_tolerates_only_shorter (hι : 0 < Fintype.card ι) (φ : G → E) (B : ℝ) (hB : ∀ g, ‖φ g‖ ≤ B)
    (x x' : ι → G) (D D' : Finset ι) (h : ∀ i, i ∉ D → x i = x' i) (d : E) (hBd : 0 < B * ‖d‖)
    (hflip : ⟪pooled (fun _ : ι => (1 : ℝ) / Fintype.card ι) φ x', d⟫ ≤ 0)
    (hcert : 2 * B * (∑ _i ∈ D', (1 : ℝ) / Fintype.card ι) * ‖d‖
      < ⟪pooled (fun _ : ι => (1 : ℝ) / Fintype.card ι) φ x, d⟫) : D'.card < D.card := by
  have hpos : ∀ _ : ι, (0 : ℝ) ≤ 1 / Fintype.card ι := fun _ => by positivity
  have h1 := tolerated_weighs_less (fun _ : ι => (1 : ℝ) / Fintype.card ι) hpos φ B hB x x' D D' h d hBd hflip hcert
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast hι
  rw [Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul] at h1
  have h3 : (D'.card : ℝ) * (1 / Fintype.card ι) * Fintype.card ι < (D.card : ℝ) * (1 / Fintype.card ι) * Fintype.card ι :=
    mul_lt_mul_of_pos_right h1 hn
  field_simp at h3
  exact_mod_cast h3

omit [DecidableEq ι] in
/-- Equal weights do not see the order of the places. -/
theorem uniform_pool_blind_to_order (c : ℝ) (φ : G → E) (x : ι → G) (σ : Equiv.Perm ι) :
    pooled (fun _ => c) φ (x ∘ σ) = pooled (fun _ => c) φ x := by
  unfold pooled
  exact Equiv.sum_comp σ (fun i => c • φ (x i))

/-- Weights that depend on the place tell two orders apart. -/
theorem places_can_tell_order :
    ∃ (w : Fin 2 → ℝ) (φ : Bool → ℝ), pooled w φ ![true, false] ≠ pooled w φ ![false, true] := by
  refine ⟨![1, 2], fun b => if b then 1 else 0, ?_⟩
  simp [pooled, Fin.sum_univ_two]

end Pooled

section Bag

variable {G F M Y : Type*} [AddCommMonoid M]

/-- A reader that sees a request through the sum of what its fragments stand for (whatever weight each fragment
has) gives the same reply to two requests with the same fragments in another order. -/
theorem fragments_blind (frag : List G → List F) (φ : F → M) (r : M → Y) {l₁ l₂ : List G}
    (h : (frag l₁).Perm (frag l₂)) : r ((frag l₁).map φ).sum = r ((frag l₂).map φ).sum := by
  rw [(h.map φ).sum_eq]

/-- So of two such requests that ask for different replies, at most one is answered. -/
theorem fragments_at_most_one (frag : List G → List F) (φ : F → M) (r : M → Y) {l₁ l₂ : List G}
    (h : (frag l₁).Perm (frag l₂)) {a₁ a₂ : Y} (hne : a₁ ≠ a₂) :
    ¬ (r ((frag l₁).map φ).sum = a₁ ∧ r ((frag l₂).map φ).sum = a₂) := by
  rintro ⟨h1, h2⟩
  rw [fragments_blind frag φ r h] at h1
  exact hne (h1.symm.trans h2)

/-- "Which word became this word?" and "This word became which word?" as words (which 0, word 1, became 2,
this 3): the same words in another order. -/
theorem same_words_other_order : ([0, 1, 2, 3, 1] : List (Fin 4)).Perm [3, 1, 2, 0, 1] := by decide

end Bag

section Scope

open RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {F : Type*}

omit [InnerProductSpace ℝ E] in
/-- Two requests whose fragments are the same except for a few have summed states at most `B` times the number of
fragments that differ apart. When two field names exchange places in the same frame, the fragments that differ are
those that reach from a name into its surroundings: the direction of the request is carried by them alone. -/
theorem exchange_moves_by_junctions (φ : F → E) (B : ℝ) (hB : ∀ f, ‖φ f‖ ≤ B) (common j₁ j₂ : Multiset F) :
    ‖((common + j₁).map φ).sum - ((common + j₂).map φ).sum‖
      ≤ B * ((Multiset.card j₁ : ℝ) + Multiset.card j₂) := by
  have hbound : ∀ m : Multiset F, ‖(m.map φ).sum‖ ≤ B * Multiset.card m := by
    intro m
    calc ‖(m.map φ).sum‖ ≤ ((m.map φ).map fun x => ‖x‖).sum := norm_multiset_sum_le _
      _ ≤ Multiset.card ((m.map φ).map fun x => ‖x‖) • B := by
          apply Multiset.sum_le_card_nsmul
          intro x hx
          obtain ⟨y, hy, rfl⟩ := Multiset.mem_map.mp hx
          obtain ⟨f, _, rfl⟩ := Multiset.mem_map.mp hy
          exact hB f
      _ = B * Multiset.card m := by rw [Multiset.card_map, Multiset.card_map, nsmul_eq_mul, mul_comm]
  rw [Multiset.map_add, Multiset.map_add, Multiset.sum_add, Multiset.sum_add, add_sub_add_left_eq_sub]
  calc ‖(j₁.map φ).sum - (j₂.map φ).sum‖ ≤ ‖(j₁.map φ).sum‖ + ‖(j₂.map φ).sum‖ := norm_sub_le _ _
    _ ≤ B * Multiset.card j₁ + B * Multiset.card j₂ := add_le_add (hbound j₁) (hbound j₂)
    _ = B * ((Multiset.card j₁ : ℝ) + Multiset.card j₂) := by ring

/-- With the sum divided by the number `n` of fragments: a reader whose margin for one member of the pair exceeds
`B (|j₁| + |j₂|) / n` times the candidates' distance gives the other member the same row. The exchange is not read. -/
theorem exchange_not_read (φ : F → E) (B : ℝ) (hB : ∀ f, ‖φ f‖ ≤ B) (common j₁ j₂ : Multiset F) (n : ℝ)
    (hn : 0 < n) (d : E)
    (hm : B * ((Multiset.card j₁ : ℝ) + Multiset.card j₂) / n * ‖d‖
      < ⟪(1 / n) • ((common + j₁).map φ).sum, d⟫) :
    0 < ⟪(1 / n) • ((common + j₂).map φ).sum, d⟫ := by
  refine Graph.stable_of_margin _ _ d _ ?_ hm
  rw [← smul_sub, norm_smul, Real.norm_of_nonneg (by positivity : (0 : ℝ) ≤ 1 / n)]
  have h := exchange_moves_by_junctions φ B hB common j₂ j₁
  have h2 : 1 / n * ‖((common + j₂).map φ).sum - ((common + j₁).map φ).sum‖
      ≤ 1 / n * (B * ((Multiset.card j₂ : ℝ) + Multiset.card j₁)) :=
    mul_le_mul_of_nonneg_left h (by positivity)
  calc 1 / n * ‖((common + j₂).map φ).sum - ((common + j₁).map φ).sum‖
      ≤ 1 / n * (B * ((Multiset.card j₂ : ℝ) + Multiset.card j₁)) := h2
    _ = B * ((Multiset.card j₁ : ℝ) + Multiset.card j₂) / n := by ring

/-- The runs of `k` neighbouring signs of a request. -/
def windows {α : Type*} (k : ℕ) (l : List α) : List (List α) :=
  (List.range (l.length + 1 - k)).map fun i => (l.drop i).take k

/-- Two names (1 and 3) with the same neighbour before (0) and after (2), in the two orders: the runs of two signs
are the same in another order, so a sum over them cannot tell which name came first. -/
theorem scope_pair_blind_at_two :
    (windows 2 ([0, 1, 2, 0, 3, 2] : List (Fin 4))).Perm (windows 2 [0, 3, 2, 0, 1, 2]) := by decide

/-- The runs of three reach past the shared neighbour and differ: one more sign of reach and the order is seen. -/
theorem scope_pair_seen_at_three :
    ¬ (windows 3 ([0, 1, 2, 0, 3, 2] : List (Fin 4))).Perm (windows 3 [0, 3, 2, 0, 1, 2]) := by decide

end Scope

end IlmTheory.Requests
