import Mathlib

namespace ClauseReferentCopy

/-- When the literal action cannot name a fresh printed word, its presence in
the answer must come from the two retained, disjoint source segments. -/
theorem literal_count_le {α : Type*} [DecidableEq α] (x : α)
    (leftPart consumed rightPart literal : List α) (fresh : x ∉ literal) :
    (leftPart ++ literal ++ rightPart).count x ≤
      (leftPart ++ consumed ++ rightPart).count x := by
  have hz : literal.count x = 0 := List.count_eq_zero.mpr fresh
  simp only [List.count_append, hz]
  omega

/-- Inserting a bound earlier span can duplicate a source word absent from
the consumed segment. This counts physical word-image identities. -/
theorem bound_adds_occurrence {α : Type*} [DecidableEq α] (x : α)
    (leftPart consumed rightPart referent : List α) (retained : x ∉ consumed)
    (copied : x ∈ referent) :
    (leftPart ++ consumed ++ rightPart).count x <
      (leftPart ++ referent ++ rightPart).count x := by
  have hz : consumed.count x = 0 := List.count_eq_zero.mpr retained
  have hn : referent.count x ≠ 0 := fun h => (List.count_eq_zero.mp h) copied
  simp only [List.count_append, hz]
  omega

/-- Once the writer has selected the action, its offsets and its binding, the
result commutes with a relabeling of word images. Selection stability is a
separate empirical requirement. -/
theorem bound_map {α β : Type*} (f : α → β) (source before after : List α)
    (start consumed bind length : ℕ) :
    (source.take start ++ before ++ (source.drop bind).take length ++ after ++
      source.drop (start + consumed)).map f =
    (source.map f).take start ++ before.map f ++
      ((source.map f).drop bind).take length ++ after.map f ++
      (source.map f).drop (start + consumed) := by
  simp [List.map_append, List.map_take, List.map_drop]

#print axioms literal_count_le
#print axioms bound_adds_occurrence
#print axioms bound_map
end ClauseReferentCopy
