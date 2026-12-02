import EvidenceWriterCeiling

/- The family order and acceptance predicates are reproduced from the two
   frozen per-image reviews by scripts/certify_span_repertoire.py. -/
namespace ReviewedSpanRepertoire
open EvidenceWriterCeiling

def pages : List Observation := [
  ⟨false, [false, false, false], by decide⟩,
  ⟨false, [false, false, false], by decide⟩,
  ⟨false, [false, true, false, true, false], by decide⟩,
  ⟨true, [false, true, false, false, true, false], by decide⟩,
  ⟨true, [true], by decide⟩,
  ⟨false, [false, false, false, false, false, false, false, false], by decide⟩,
  ⟨false, [false, false, true, true], by decide⟩,
  ⟨false, [false, false, false, false, false, true, true, false], by decide⟩,
  ⟨true, [false, false, false, true, false, false, true, false, true, true], by decide⟩,
  ⟨false, [false, false, false, false, false, true, true], by decide⟩,
  ⟨true, [true, true], by decide⟩,
  ⟨false, [false], by decide⟩
]

theorem observed : errors pages = 8 ∧ unreachable pages = 4
    ∧ missed pages = 4 := by decide

theorem observed_partition : errors pages = unreachable pages + missed pages :=
  decompose pages

private theorem unavailableCount (xs : List Observation) :
    unreachable xs = ((xs.map (fun o => o.alternatives)).filter (fun v => !v.any id)).length := by
  induction xs with
  | nil => rfl
  | cons o tail ih =>
    cases h : o.alternatives.any id <;> simp [unreachable, reachable, h] at ih ⊢ <;> omega

/-- Any writer selecting from these same alternatives loses at least as many
pages as have no accepted production, even if its selection is perfect. -/
theorem any_selector (other : List Observation)
    (same : other.map (fun o => o.alternatives) = pages.map (fun o => o.alternatives)) :
    4 ≤ errors other := by
  have h : unreachable other = unreachable pages := by
    rw [unavailableCount other, unavailableCount pages, same]
  have k := decompose other
  have n := observed.2.1
  omega

#print axioms observed
#print axioms observed_partition
#print axioms any_selector
end ReviewedSpanRepertoire
