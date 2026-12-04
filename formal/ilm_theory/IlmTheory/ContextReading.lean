import IlmTheory.Graph

/-! # Context-dependent readings of one fixed native word image

Rows are annotated occurrences of the same focal ink for one scoring field.
An empty acceptable set records a strict miss for every admissible output.
The ceiling is an in-sample maximum, never a claim about what a fitted reader
does on another occurrence.
-/
namespace IlmTheory.ContextReading

open Finset
open scoped BigOperators

variable {I C Y : Type*} [Fintype I] [Fintype C] [Fintype Y] [DecidableEq C] [DecidableEq Y]

/-- Row count credited to one native output label in a single context cell. -/
def cell (ctx : I → C) (A : I → Finset Y) (c : C) (y : Y) : ℕ :=
  (univ.filter fun i => ctx i = c ∧ y ∈ A i).card

omit [Fintype Y] in
/-- Count the actual reader by cells. A cell may contain repeated observations
and different edition labels; an unreachable label contributes zero hits. -/
theorem context_hits_by_cell (ctx : I → C) (A : I → Finset Y) (read : C → Y) :
    Graph.successes ctx A read = ∑ c, cell ctx A c (read c) := by
  unfold Graph.successes
  rw [Finset.card_eq_sum_card_fiberwise (f := ctx) (t := univ) (fun i _ => mem_univ _)]
  refine sum_congr rfl fun c _ => ?_
  unfold cell
  congr 1
  ext i
  simp only [mem_filter, mem_univ, true_and]
  constructor
  · rintro ⟨ha, h⟩
    exact ⟨h, h ▸ ha⟩
  · rintro ⟨h, ha⟩
    exact ⟨h.symm ▸ ha, h⟩

/-- Exact gap between the attainable context ceiling and any fixed readout.
A pooled maximizer used in every cell gives the exact price of hiding context. -/
theorem context_deficit_sum (ctx : I → C) (A : I → Finset Y) (read : C → Y) :
    (∑ c, Graph.classBest ctx A c) - Graph.successes ctx A read =
      ∑ c, (Graph.classBest ctx A c - cell ctx A c (read c)) := by
  rw [context_hits_by_cell]
  have bound (c : C) : cell ctx A c (read c) ≤ Graph.classBest ctx A c :=
    Finset.le_sup (f := cell ctx A c) (mem_univ (read c))
  have eq : (∑ c, (Graph.classBest ctx A c - cell ctx A c (read c))) +
      (∑ c, cell ctx A c (read c)) = ∑ c, Graph.classBest ctx A c := by
    rw [← sum_add_distrib]
    exact sum_congr rfl fun c _ => Nat.sub_add_cancel (bound c)
  omega

/-- The best constant reading of this pictured word on the annotated rows. -/
def wordBest (ctx : I → C) (A : I → Finset Y) :=
  univ.sup fun y => Graph.successes ctx A (fun _ => y)

/-- Equality of the two attainable ceilings is equivalent to a common
maximizer in every cell. Ties, empty cells and all-unreadable targets impose
exactly their actual constraints. -/
theorem lexical_ceiling_eq_iff_common_mode [Nonempty Y] (ctx : I → C) (A : I → Finset Y) :
    wordBest ctx A = ∑ c, Graph.classBest ctx A c ↔
      ∃ y : Y, ∀ c, cell ctx A c y = Graph.classBest ctx A c := by
  obtain ⟨winner, _, wins⟩ := Finset.exists_mem_eq_sup (univ : Finset Y) univ_nonempty
    (fun y => Graph.successes ctx A (fun _ => y))
  change wordBest ctx A = Graph.successes ctx A (fun _ => winner) at wins
  constructor
  · intro eq
    refine ⟨winner, fun c => ?_⟩
    have gap := context_deficit_sum ctx A (fun _ => winner)
    rw [← wins, eq, Nat.sub_self] at gap
    have h := Finset.sum_eq_zero_iff.mp gap.symm c (mem_univ c)
    exact le_antisymm (Finset.le_sup (f := cell ctx A c) (mem_univ winner)) (Nat.le_of_sub_eq_zero h)
  · rintro ⟨w, hw⟩
    apply le_antisymm
    · rw [wins]
      exact Graph.successes_le_ceiling ctx A _
    · have hits := context_hits_by_cell ctx A (fun _ => w)
      simp_rw [hw] at hits
      rw [← hits]
      exact Finset.le_sup (f := fun y => Graph.successes ctx A (fun _ => y)) (mem_univ w)

/-- Exact empirical gain for the two *fitted* choices on any scored roster.
Relative to its attainable refinement gain, add the shortfall of the TRAIN
constant and subtract the contextual reader's within-cell deficits. Either
shortfall can be positive on fresh data. -/
theorem measured_gain_from_cell_deficits (ctx : I → C) (A : I → Finset Y)
    (fitted : C → Y) (baseline : Y) :
    (Graph.successes ctx A fitted : ℤ) - Graph.successes ctx A (fun _ => baseline) =
      ((∑ c, Graph.classBest ctx A c : ℕ) - wordBest ctx A : ℤ) +
      ((wordBest ctx A - Graph.successes ctx A (fun _ => baseline) : ℕ) : ℤ) -
      ((∑ c, (Graph.classBest ctx A c - cell ctx A c (fitted c)) : ℕ) : ℤ) := by
  have pooled : Graph.successes ctx A (fun _ => baseline) ≤ wordBest ctx A :=
    Finset.le_sup (f := fun y => Graph.successes ctx A (fun _ => y)) (mem_univ baseline)
  have bound := Graph.successes_le_ceiling ctx A fitted
  rw [← context_deficit_sum, Nat.cast_sub pooled, Nat.cast_sub bound]
  ring

/-- Fixed ink, two equipopulous context cells. The first cell ties, the
second forces label true. A reader choosing false on the tie reaches the
word-only ceiling; exchanging the two contexts still costs two of four hits. -/
theorem exchanged_drop_with_zero_lexical_gain :
    let ctx : Bool × Bool → Bool := Prod.fst
    let A : Bool × Bool → Finset Bool := fun i => {i.1 || i.2}
    wordBest ctx A = 3 ∧ (∑ c, Graph.classBest ctx A c) = 3 ∧
    Graph.successes ctx A id = 3 ∧ Graph.successes (fun i => !(ctx i)) A id = 1 := by
  decide

section Noise

variable [DecidableEq I]
variable (rows : Finset I) (ctx : I → C) (A : I → Finset Y) (read : C → Y)
variable (allowed : I → Finset C)

/-- Eligible rows on which a permitted donor can destroy an intact hit.
The replacement can be chosen per occurrence. -/
def vulnerable : Finset I :=
  rows.filter fun i => read (ctx i) ∈ A i ∧ ∃ d ∈ allowed i, read d ∉ A i

/-- Number of intact hits lost under a specified replacement. Repairs are
counted separately and can only improve the resulting net score. -/
def harmed (donor : I → C) : Finset I :=
  rows.filter fun i => read (ctx i) ∈ A i ∧ read (donor i) ∉ A i

omit [Fintype I] [Fintype C] [Fintype Y] [DecidableEq I] in
/-- At an occurrence budget k the number of destroyed hits is bounded both by
k and by the intact hits that some permitted context could overturn. -/
theorem damaged_hits_budget (donor : I → C) (k : ℕ)
    (valid : ∀ i ∈ rows, donor i ≠ ctx i → donor i ∈ allowed i)
    (budget : (rows.filter fun i => donor i ≠ ctx i).card ≤ k) :
    (harmed rows ctx A read donor).card ≤ min k (vulnerable rows ctx A read allowed).card := by
  have changed : harmed rows ctx A read donor ⊆ rows.filter fun i => donor i ≠ ctx i := by
    intro i hi
    obtain ⟨mem, hit, miss⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨mem, fun same => miss (same.symm ▸ hit)⟩
  apply le_min ((card_le_card changed).trans budget)
  apply card_le_card
  intro i hi
  obtain ⟨mem, hit, miss⟩ := mem_filter.mp hi
  exact mem_filter.mpr ⟨mem, hit, donor i, valid i mem (mem_filter.mp (changed hi)).2, miss⟩

omit [Fintype I] [Fintype C] [Fintype Y] in
/-- Sharp for independent per-row corruptions: choose up to k vulnerable
occurrences and preserve every other observation. This loses exactly that many
hits and repairs none. A preassigned exchange can impose extra constraints. -/
theorem damaged_hits_budget_attained (k : ℕ) :
    ∃ donor : I → C, (∀ i ∈ rows, donor i ≠ ctx i → donor i ∈ allowed i) ∧
      (rows.filter fun i => donor i ≠ ctx i).card ≤ k ∧
      (harmed rows ctx A read donor).card = min k (vulnerable rows ctx A read allowed).card ∧
      ∀ i ∈ rows, read (ctx i) ∉ A i → donor i = ctx i := by
  classical
  let v := vulnerable rows ctx A read allowed
  obtain ⟨bad, sub, size⟩ := Finset.exists_subset_card_eq (min_le_right k v.card)
  have hv (i : I) (hi : i ∈ bad) := (mem_filter.mp (sub hi)).2
  let donor (i : I) := if h : i ∈ bad then (hv i h).2.choose else ctx i
  have chosen (i : I) (h : i ∈ bad) : donor i ∈ allowed i ∧ read (donor i) ∉ A i := by
    simpa [donor, h] using (hv i h).2.choose_spec
  have affected : (rows.filter fun i => donor i ≠ ctx i) = bad := by
    ext i
    constructor
    · intro hi; by_contra h
      exact (mem_filter.mp hi).2 (by simp [donor,h])
    · intro h
      refine mem_filter.mpr ⟨(mem_filter.mp (sub h)).1, ?_⟩
      exact fun same => (chosen i h).2 (same.symm ▸ (hv i h).1)
  refine ⟨donor, ?_, affected ▸ (size ▸ min_le_left _ _), ?_, ?_⟩
  · intro i mem different
    exact (chosen i (affected ▸ mem_filter.mpr ⟨mem,different⟩)).1
  · have harm : harmed rows ctx A read donor = bad := by
      ext i
      constructor
      · intro hi
        obtain ⟨mem,hit,miss⟩ := mem_filter.mp hi
        exact affected ▸ mem_filter.mpr ⟨mem,fun same => miss (same.symm ▸ hit)⟩
      · intro hi
        exact mem_filter.mpr ⟨(mem_filter.mp (sub hi)).1, (hv i hi).1, (chosen i hi).2⟩
    rw [harm]; exact size
  · intro i _ miss
    have keep : i ∉ bad := fun hi => miss (hv i hi).1
    simp [donor, keep]

end Noise
end IlmTheory.ContextReading
