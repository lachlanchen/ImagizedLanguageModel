import Std

namespace OneRowReply

/-- On a pair with two distinct acceptable target values, one unchanged output can match at most one. -/
theorem one_of_two {Y : Type} [DecidableEq Y] (written a b : Y) (different : a ≠ b) :
    (if written = a then 1 else 0) + (if written = b then 1 else 0) ≤ (1 : Nat) := by
  by_cases h : written = a
  · subst written
    simp [different]
  · simp [h]
    split <;> decide

/-- Fix the question, head and printed keys. If a reply sees only the selected row,
varying the two independent facts gives at most two exact full replies on the four pages.
This applies to an arbitrary image-output writer, including one that draws new glyphs. -/
theorem one_row_four_pages {Y : Type} [DecidableEq Y]
    (write : Bool → Bool → Y) (target : Bool → Bool → Y)
    (usesOne : (∀ a, write a false = write a true) ∨
               (∀ b, write false b = write true b))
    (separatesB : ∀ a, target a false ≠ target a true)
    (separatesA : ∀ b, target false b ≠ target true b) :
    (if write false false = target false false then 1 else 0) +
    (if write false true = target false true then 1 else 0) +
    (if write true false = target true false then 1 else 0) +
    (if write true true = target true true then 1 else 0) ≤ (2 : Nat) := by
  rcases usesOne with h | h
  · have u := one_of_two (write false false) _ _ (separatesB false)
    have v := one_of_two (write true false) _ _ (separatesB true)
    rw [← h false, ← h true]
    omega
  · have u := one_of_two (write false false) _ _ (separatesA false)
    have v := one_of_two (write false true) _ _ (separatesA true)
    rw [← h false, ← h true]
    omega

#print axioms one_row_four_pages
end OneRowReply
