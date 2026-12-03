import IlmTheory.Graph

/-! A cue is selected once from a question and used on every page. Take V to be
the vector of (pixels, stop) over the fixed panel of pages. -/
namespace IlmTheory.ScopePairs

/-- Some deterministic readout of the frozen question features gets the whole
roster right iff each entire target vector has a cue witness and targets agree
on every fibre of the features. The writer is fixed throughout. -/
theorem exact_roster_iff {I S C V : Type*} [Nonempty C]
    (feature : I → S) (write : C → V) (target : I → V) :
    (∃ chooseCue : S → C, ∀ i, write (chooseCue (feature i)) = target i) ↔
    (∀ i, ∃ c, write c = target i) ∧
    (∀ i j, feature i = feature j → target i = target j) := by
  classical
  constructor
  · rintro ⟨chooseCue, ok⟩
    exact ⟨fun i => ⟨_, ok i⟩, fun i j h => by rw [← ok i, ← ok j, h]⟩
  · rintro ⟨realizable, same⟩
    choose cue hit using realizable
    let lookup (s : S) : C := if h : ∃ i, feature i = s then cue h.choose else Classical.arbitrary C
    refine ⟨lookup, fun i => ?_⟩
    have h : ∃ j, feature j = feature i := ⟨i, rfl⟩
    simp only [lookup, dif_pos h]
    exact (hit _).trans (same _ _ h.choose_spec)

/-- A common cue cannot hit two different target vectors, even when the
representations supplied to a learned router were different. -/
theorem chosen_collision_misses {S C V : Type*} (route : S → C) (write : C → V)
    {x z : S} {u v : V} (h : route x = route z) (different : u ≠ v) :
    ¬ (write (route x) = u ∧ write (route z) = v) := by
  rintro ⟨hu, hv⟩
  exact different (hu.symm.trans ((congrArg write h).trans hv))

/-- The best common response gets at most one hit on each differing page
and two on each equal page. This holds even for unrestricted output vectors. -/
theorem common_reply_page_ceiling {P Y : Type*} [DecidableEq P] [DecidableEq Y]
    (pages : Finset P) (a b reply : P → Y) :
    (pages.filter fun p => reply p = a p).card + (pages.filter fun p => reply p = b p).card
      ≤ pages.card + (pages.filter fun p => a p = b p).card := by
  let l := pages.filter fun p => reply p = a p
  let r := pages.filter fun p => reply p = b p
  change l.card + r.card ≤ _
  rw [← Finset.card_union_add_card_inter]
  apply Nat.add_le_add <;> apply Finset.card_le_card
  · exact Finset.union_subset (Finset.filter_subset _ _) (Finset.filter_subset _ _)
  · intro p hp
    obtain ⟨hl, hr⟩ := Finset.mem_inter.mp hp
    obtain ⟨hm, ha⟩ := Finset.mem_filter.mp hl
    exact Finset.mem_filter.mpr ⟨hm, ha.symm.trans (Finset.mem_filter.mp hr).2⟩

end IlmTheory.ScopePairs
