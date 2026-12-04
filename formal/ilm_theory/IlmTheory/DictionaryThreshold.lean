import Mathlib
import Mathlib.Data.List.EditDistance.Defs

/-! # No omitted dictionary tie below a FIT edit distance

Edits are unit-cost insertion, deletion and unequal-sign substitution.
The strongest FIT distance supplies the strict admission threshold.
-/

namespace IlmTheory.DictionaryThreshold

variable {α : Type} [DecidableEq α]

abbrev distance (x y : List α) := levenshtein Levenshtein.defaultCost x y

/-- Every edit alignment within radius r leaves an ordered common signature
after at most r deletions from each form. Both budgets matter for substitution. -/
theorem common_deletion_signature (xs ys : List α) (r : Nat) (h : distance xs ys ≤ r) :
    ∃ z : List α, z.Sublist xs ∧ z.Sublist ys ∧
      xs.length ≤ z.length + r ∧ ys.length ≤ z.length + r := by
  induction xs generalizing ys r with
  | nil =>
    have hn (l : List α) : distance [] l = l.length := by
      induction l with
      | nil => rfl
      | cons b bs ih =>
          rw [distance, levenshtein_nil_cons]
          change 1 + distance [] bs = bs.length + 1
          omega
    exact ⟨[], .slnil, List.nil_sublist _, by simp, by simpa [hn] using h⟩
  | cons a as ih =>
    induction ys generalizing r with
    | nil =>
      have hn (l : List α) : distance l [] = l.length := by
        induction l with
        | nil => rfl
        | cons b bs ih' =>
          rw [distance, levenshtein_cons_nil]
          change 1 + distance bs [] = bs.length + 1
          omega
      exact ⟨[], List.nil_sublist _, .slnil, by simpa [hn] using h, by simp⟩
    | cons b bs jh =>
      rw [distance, levenshtein_cons_cons] at h
      change min (1 + distance as (b :: bs))
        (min (1 + distance (a :: as) bs) ((if a = b then 0 else 1) + distance as bs)) ≤ r at h
      rcases min_le_iff.mp h with del | alt
      · obtain ⟨z, hx, hy, lx, ly⟩ := ih (b :: bs) (r-1) (by omega)
        exact ⟨z, hx.cons a, hy, by simp; omega, by omega⟩
      · rcases min_le_iff.mp alt with ins | sub
        · obtain ⟨z, hx, hy, lx, ly⟩ := jh (r-1) (by omega)
          exact ⟨z, hx, hy.cons b, by omega, by simp; omega⟩
        · by_cases eq : a = b
          · subst b
            obtain ⟨z, hx, hy, lx, ly⟩ := ih bs r (by simpa using sub)
            exact ⟨a :: z, hx.cons₂ _, hy.cons₂ _, by simp; omega, by simp; omega⟩
          · simp only [if_neg eq] at sub
            obtain ⟨z, hx, hy, lx, ly⟩ := ih bs (r-1) (by omega)
            exact ⟨z, hx.cons a, hy.cons b, by simp; omega, by simp; omega⟩

def overlap (xs ys : List α) := Multiset.card ((xs : Multiset α) ∩ (ys : Multiset α))

/-- The inverted unigram table may reject a form if the larger directional
multiset deficit exceeds the radius. Multiplicities include repeated signs. -/
theorem sign_deficit_le_edit (xs ys : List α) :
    max xs.length ys.length - overlap xs ys ≤ distance xs ys := by
  obtain ⟨z, hx, hy, lx, ly⟩ := common_deletion_signature xs ys _ (le_refl _)
  have hsub : (z : Multiset α) ≤ (xs : Multiset α) ∩ (ys : Multiset α) :=
    Multiset.le_inter (Multiset.coe_le.mpr hx.subperm) (Multiset.coe_le.mpr hy.subperm)
  have hz : z.length ≤ overlap xs ys := Multiset.card_le_card hsub
  omega

/-- With a radius of one the signature is either the original spelling or one
of its single-position deletions. This executable construction includes both. -/
def signatures : List α → List (List α)
  | [] => [[]]
  | x :: xs => xs :: (signatures xs).map (x :: ·)

omit [DecidableEq α] in
theorem mem_one_signatures_iff (s xs : List α) :
    s ∈ signatures xs ↔ s.Sublist xs ∧ xs.length ≤ s.length + 1 := by
  induction xs generalizing s with
  | nil => simp [signatures]
  | cons a xs ih =>
    simp only [signatures, List.mem_cons, List.mem_map]
    constructor
    · rintro (rfl | ⟨q,hq,rfl⟩)
      · exact ⟨(List.Sublist.refl _).cons _, by simp⟩
      · obtain ⟨sub, bound⟩ := (ih _).mp hq
        exact ⟨sub.cons₂ _, by simp; omega⟩
    · rintro ⟨sub, bound⟩
      cases sub with
      | cons _ h =>
        have hl := h.length_le
        exact Or.inl (h.eq_of_length (by simp at bound; omega))
      | cons₂ _ h =>
        exact Or.inr ⟨_, (ih _).mpr ⟨h, by simp at bound; omega⟩, rfl⟩

theorem one_edit_has_indexed_signature (xs ys : List α) (h : distance xs ys ≤ 1) :
    ∃ s ∈ signatures xs, s ∈ signatures ys := by
  obtain ⟨s, hx, hy, lx, ly⟩ := common_deletion_signature xs ys 1 h
  exact ⟨s, (mem_one_signatures_iff _ _).mpr ⟨hx,lx⟩, (mem_one_signatures_iff _ _).mpr ⟨hy,ly⟩⟩

/-- A shared deletion signature alone cannot certify distance one. Transposing
two unequal signs still requires two unit-cost edits in this motor. -/
theorem signature_false_positive :
    ([1] : List Nat) ∈ signatures [1,2] ∧ [1] ∈ signatures [2,1] ∧
    distance [1,2] [2,1] = 2 := by decide

/-- Form addresses with global minimum distance strictly below the FIT radius. -/
def minimaBelow {I : Type} [DecidableEq I] (pool : Finset I) (score : I → Nat) (d : Nat) :=
  pool.filter fun i => score i < d ∧ ∀ j ∈ pool, score i ≤ score j

theorem all_closer_ties_preserved {I : Type} [DecidableEq I] (full checked : Finset I)
    (score : I → Nat) (d : Nat) (sub : checked ⊆ full)
    (keep : ∀ i ∈ full, score i < d → i ∈ checked) :
    minimaBelow checked score d = minimaBelow full score d := by
  ext i
  simp only [minimaBelow, Finset.mem_filter]
  constructor
  · rintro ⟨hi, hd, best⟩
    refine ⟨sub hi, hd, fun j hj => ?_⟩
    by_contra! better
    exact (Nat.not_lt_of_ge (best j (keep j hj (lt_trans better hd)))) better
  · rintro ⟨hi, hd, best⟩
    exact ⟨keep i hi hd, hd, fun j hj => best j (sub hj)⟩

/-- All raw labels and original witnesses can be projected from tied addresses,
even if an individual form has multiple entries or a label is absent from FIT. -/
theorem all_tied_witnesses_preserved {I W : Type} [DecidableEq I] [DecidableEq W]
    (full checked : Finset I) (score : I → Nat) (d : Nat) (witnesses : I → Finset W)
    (sub : checked ⊆ full) (keep : ∀ i ∈ full, score i < d → i ∈ checked) :
    (minimaBelow checked score d).biUnion witnesses =
      (minimaBelow full score d).biUnion witnesses := by
  rw [all_closer_ties_preserved full checked score d sub keep]

end IlmTheory.DictionaryThreshold
