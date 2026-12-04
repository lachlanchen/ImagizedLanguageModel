import IlmTheory.GlossTransfer

/-!
# Certificates for a two-view lexical gallery

A row binds an exemplar to a head and its dictionary gloss. The score is the
mean of two inner products of the supplied normalized image descriptors.
Uncertain score intervals may include both numerical error and unexamined
coordinates. Equality at a cutoff can change either an address or its head.
-/

namespace IlmTheory.SealRetrieval

open RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The cheap term includes one complete view and the inspected coordinates
of the second. Its remaining inner product and an implementation error are
both covered by this radius, with no exact-unit norm assumption. -/
theorem two_view_residual_interval (cheap reported err : ℝ) (qTail rowTail : E)
    (h : |reported - (cheap + ⟪qTail, rowTail⟫ / 2)| ≤ err) :
    |reported - cheap| ≤ err + ‖qTail‖ * ‖rowTail‖ / 2 := by
  have split : reported - cheap =
      (reported - (cheap + ⟪qTail, rowTail⟫ / 2)) + ⟪qTail, rowTail⟫ / 2 := by ring
  rw [split]
  refine (abs_add _ _).trans (add_le_add h ?_)
  rw [abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2)]
  exact div_le_div_of_nonneg_right (abs_real_inner_le_norm _ _) (by norm_num)

/-- Grouping optical residual coordinates by spatial cell gives a tighter
screen. Sum a separate Cauchy bound per cell before arithmetic averaging. -/
theorem spatial_residual_upper {B : Type*} (cells : Finset B)
    (q row : B → E) (cheap reported err : ℝ)
    (h : reported ≤ cheap + (∑ b ∈ cells, ⟪q b, row b⟫) / 2 + err) :
    reported ≤ cheap + (∑ b ∈ cells, ‖q b‖ * ‖row b‖) / 2 + err := by
  have budget : (∑ b ∈ cells, ⟪q b, row b⟫) ≤ ∑ b ∈ cells, ‖q b‖ * ‖row b‖ :=
    Finset.sum_le_sum fun b _ => real_inner_le_norm _ _
  linarith

variable {I H G : Type*}

section Ranking
variable [DecidableEq H]

/-- Distinct heads with at least one exemplar strictly above the row score. -/
noncomputable def aboveHeads (pool : Finset I) (head : I → H) (score : I → ℝ) (t : ℝ) :=
  (pool.filter fun i => t < score i).image head

/-- Keep every within-head maximizing exemplar at every tied head rank below k. -/
def rankedWitness (pool : Finset I) (head : I → H) (score : I → ℝ) (k : ℕ) (i : I) :=
  i ∈ pool ∧ (∀ j ∈ pool, head j = head i → score j ≤ score i) ∧
    (aboveHeads pool head score (score i)).card < k

/-- Distinct heads with a witnessed lower bound of at least t establish a safe
cutoff. Multiple exemplars of one head contribute only once. -/
theorem fewer_than_k_implies_at_cut (anchors pool : Finset I) (head : I → H)
    (score : I → ℝ) (k : ℕ) (t : ℝ) (includeA : anchors ⊆ pool)
    (enough : k ≤ (anchors.image head).card) (atCut : ∀ a ∈ anchors, t ≤ score a)
    (i : I) (rank : (aboveHeads pool head score (score i)).card < k) : t ≤ score i := by
  by_contra! small
  have incl : anchors.image head ⊆ aboveHeads pool head score (score i) := by
    intro h hh
    obtain ⟨a, ha, rfl⟩ := Finset.mem_image.mp hh
    exact Finset.mem_image.mpr ⟨a, Finset.mem_filter.mpr
      ⟨includeA ha, lt_of_lt_of_le small (atCut a ha)⟩, rfl⟩
  exact (Nat.not_lt_of_ge (le_trans enough (Finset.card_le_card incl))) rank

/-- Pruning strictly below a witnessed cutoff preserves the complete ranked
exemplar set, including all ties, before deterministic tie ordering. -/
theorem ranked_witnesses_preserved (pool kept anchors : Finset I)
    (head : I → H) (score : I → ℝ) (k : ℕ) (t : ℝ)
    (sub : kept ⊆ pool) (keep : ∀ i ∈ pool, t ≤ score i → i ∈ kept)
    (ha : anchors ⊆ kept) (enough : k ≤ (anchors.image head).card)
    (strong : ∀ a ∈ anchors, t ≤ score a) (i : I) :
    rankedWitness kept head score k i ↔ rankedWitness pool head score k i := by
  have same (hi : t ≤ score i) :
      aboveHeads kept head score (score i) = aboveHeads pool head score (score i) := by
    unfold aboveHeads
    congr 1
    ext j
    simp only [Finset.mem_filter]
    exact ⟨fun h => ⟨sub h.1, h.2⟩, fun h => ⟨keep j h.1 (hi.trans h.2.le), h.2⟩⟩
  constructor
  · rintro ⟨mem, best, rank⟩
    have hi := fewer_than_k_implies_at_cut anchors kept head score k t ha enough strong i rank
    refine ⟨sub mem, fun j hj eq => ?_, (same hi) ▸ rank⟩
    by_contra! better
    exact (not_lt_of_ge (best j (keep j hj (hi.trans better.le)) eq)) better
  · rintro ⟨mem, best, rank⟩
    have hi := fewer_than_k_implies_at_cut anchors pool head score k t
      (ha.trans sub) enough strong i rank
    exact ⟨keep i mem hi, fun j hj => best j (sub hj), (same hi).symm ▸ rank⟩

end Ranking

/-- Earlier keys win exact score ties. The key can include both head and
exemplar order when the gallery first maximizes within a head. -/
def wins {K : Type*} [LinearOrder K] (key : I → K) (score : I → ℝ) (i : I) :=
  ∀ j, score j ≤ score i ∧ (key j < key i → score j < score i)

/-- Exact set of possible first keys under independently bounded row scores.
Tying an earlier key is insufficient. Raising the proposed winner to its
upper endpoint and taking every other lower endpoint witnesses sufficiency. -/
theorem possible_winner_iff {K : Type*} [LinearOrder K] [DecidableEq I]
    (key : I → K) (lo hi : I → ℝ) (valid : ∀ i, lo i ≤ hi i) (i : I) :
    (∃ s : I → ℝ, (∀ j, lo j ≤ s j ∧ s j ≤ hi j) ∧ wins key s i) ↔
      ∀ j, lo j ≤ hi i ∧ (key j < key i → lo j < hi i) := by
  constructor
  · rintro ⟨s, hs, hw⟩ j
    exact ⟨(hs j).1.trans ((hw j).1.trans (hs i).2), fun earlier =>
      lt_of_le_of_lt (hs j).1 (lt_of_lt_of_le ((hw j).2 earlier) (hs i).2)⟩
  · intro bound
    refine ⟨fun j => if j = i then hi j else lo j, ?_, ?_⟩
    · intro j
      by_cases e : j = i <;> simp [e, valid]
    · intro j
      by_cases eq : j = i
      · subst j
        simp
      · simpa [eq] using bound j

/-- The gloss of every possible deterministic winner is fixed exactly when
every feasible winning address maps to that gloss. Several heads may qualify. -/
theorem gloss_certificate_iff {K : Type*} [LinearOrder K] [DecidableEq I]
    (key : I → K) (lo hi : I → ℝ) (valid : ∀ i, lo i ≤ hi i)
    (gloss : I → G) (target : G) :
    (∀ (s : I → ℝ), (∀ j, lo j ≤ s j ∧ s j ≤ hi j) → ∀ i, wins key s i → gloss i = target) ↔
      ∀ i, (∀ j, lo j ≤ hi i ∧ (key j < key i → lo j < hi i)) → gloss i = target := by
  constructor
  · intro all i h
    obtain ⟨s, hs, hw⟩ := (possible_winner_iff key lo hi valid i).mpr h
    exact all s hs i hw
  · intro agreed s hs i hw
    exact agreed i ((possible_winner_iff key lo hi valid i).mp ⟨s, hs, hw⟩)

end IlmTheory.SealRetrieval
