import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-! Native word bitmaps may be elements of any alphabet. A fixed action gives
two clauses. Observing the exact printed answer determines the first cut and,
conditional on a resumption, the length of the copied opening. It need not
determine which occurrence of identical ink was copied. -/
namespace VisualClauseSplice

variable {α : Type*}

def emit (s : List α) (dot : α) (c r b e : ℕ) : List α × List α :=
  (s.take c ++ [dot], (s.drop b).take (e - b) ++ s.drop r)

theorem action_lengths (s : List α) (dot : α) {c r b e : ℕ}
    (hc : c ≤ s.length) (hb : b ≤ e) (he : e ≤ r) (hr : r ≤ s.length) :
    (emit s dot c r b e).1.length = c + 1 ∧
    (emit s dot c r b e).2.length = (e - b) + (s.length - r) := by
  have h : e - b ≤ (s.drop b).length := by simp only [List.length_drop]; omega
  simp [emit, List.length_take_of_le hc, List.length_take_of_le h]

/-- This is a length-indexed equality test. At a proposed r, there is precisely
one opening length to look for, and both the opening and suffix must match. -/
theorem align_iff (s left right : List α) (dot : α) {c r b e : ℕ}
    (hc : c ≤ s.length) (hb : b ≤ e) (he : e ≤ r) (hr : r ≤ s.length) :
    emit s dot c r b e = (left, right) ↔
      left = s.take c ++ [dot] ∧
      c + 1 = left.length ∧
      right.length = (e-b) + (s.length-r) ∧
      right.take (e-b) = (s.drop b).take (e-b) ∧
      right.drop (e-b) = s.drop r := by
  have hlen : ((s.drop b).take (e-b)).length = e-b := by
    apply List.length_take_of_le
    simp only [List.length_drop]
    omega
  constructor
  · intro h
    obtain ⟨hl, hrr⟩ := Prod.mk.inj h
    subst left
    subst right
    have lens := action_lengths s dot hc hb he hr
    refine ⟨rfl, lens.1.symm, lens.2, ?_, ?_⟩
    · simpa only [hlen] using List.take_left ((s.drop b).take (e-b)) (s.drop r)
    · simpa only [hlen] using List.drop_left ((s.drop b).take (e-b)) (s.drop r)
  · rintro ⟨rfl, _, _, hp, hs⟩
    apply Prod.ext
    · rfl
    · change (s.drop b).take (e-b) ++ s.drop r = right
      rw [← hp, ← hs, List.take_append_drop]

/-- If the base suffix can be extended to an earlier legal resume, any exact
later action yields an exact action there with the same begin and a shorter
opening. This justifies testing only the earliest matching suffix during fit.
The length premise rules out a suffix longer than the entire second clause. -/
theorem earlier_resume_complete (s left right : List α) (dot : α)
    {c r b e r₀ k : ℕ} (hc : c ≤ r₀) (hr₀ : r₀ ≤ r) (hr : r ≤ s.length)
    (hb : b ≤ e) (he : e ≤ r)
    (same : emit s dot c r b e = (left, right))
    (width : k + (s.length - r₀) = right.length)
    (suffix : right.drop k = s.drop r₀) :
    b + k ≤ r₀ ∧ emit s dot c r₀ b (b + k) = (left, right) := by
  have hc' : c ≤ s.length := by omega
  obtain ⟨leftEq, lengthLeft, lengthRight, prefixEq, _⟩ :=
    (align_iff s left right dot hc' hb he hr).mp same
  have smaller : k ≤ e-b := by omega
  have before : b+k ≤ r₀ := by omega
  have short := congrArg (List.take k) prefixEq
  simp only [List.take_take, Nat.min_eq_left smaller] at short
  refine ⟨before, (align_iff s left right dot hc' (by omega) before (by omega)).mpr ?_⟩
  simpa only [Nat.add_sub_cancel_left] using
    And.intro leftEq (And.intro lengthLeft (And.intro width.symm (And.intro short suffix)))

/-- The printed second clause identifies a span of ink but can leave its
address unidentifiable, even when the first cut and resume are known. -/
theorem same_surface_iff (s : List α) (dot : α) (c r b e b' e' : ℕ) :
    emit s dot c r b e = emit s dot c r b' e' ↔
      (s.drop b).take (e-b) = (s.drop b').take (e'-b') := by
  simp [emit]

/-- Without a copied opening, disjoint cuts cannot increase the multiplicity
of a pictured word other than the period motor. -/
theorem no_copy_count (s : List α) [DecidableEq α] (dot key : α)
    (hne : key ≠ dot) {c r : ℕ} (hcr : c ≤ r) :
    (emit s dot c r 0 0).1.count key + (emit s dot c r 0 0).2.count key
      ≤ s.count key := by
  have mid := congrArg (List.count key) (List.take_append_drop (r-c) (s.drop c))
  have all := congrArg (List.count key) (List.take_append_drop c s)
  have hrc : r-c+c = r := by omega
  simp only [List.count_append, List.drop_drop, hrc] at mid all
  have hz : [dot].count key = 0 := List.count_eq_zero.mpr (by simpa using hne)
  simp only [emit, List.count_append, hz, Nat.add_zero, Nat.sub_self,
    List.take_zero, List.nil_append]
  omega

#print axioms action_lengths
#print axioms align_iff
#print axioms earlier_resume_complete
#print axioms same_surface_iff
#print axioms no_copy_count

end VisualClauseSplice
