import Mathlib

/-! An aligned editor preserves the same outer words in a source and its answer.
Enumerating equal prefixes, then equal suffixes of the remaining words, is an
exact reachability test for any one-gap copy/ink motor. -/

namespace IlmTheory.StandaloneEdit

variable {G : Type*} [DecidableEq G]

/-- Residual streams after stripping any common prefix, including the empty one. -/
def tails : List G → List G → List (List G × List G)
  | a :: xs, b :: ys => (a :: xs, b :: ys) ::
      (if a = b then tails xs ys else [])
  | xs, ys => [(xs, ys)]

theorem mem_tails {xs ys u v : List G} :
    (u, v) ∈ tails xs ys ↔ ∃ p, xs = p ++ u ∧ ys = p ++ v := by
  induction xs generalizing ys with
  | nil =>
    constructor
    · intro h
      simp [tails] at h
      exact ⟨[], h.1.symm, h.2.symm⟩
    · rintro ⟨_ | ⟨a,p⟩, h, k⟩
      · simp_all [tails]
      · simp at h
  | cons a xs ih =>
    cases ys with
    | nil =>
      constructor
      · intro h
        simp [tails] at h
        exact ⟨[], h.1.symm, h.2.symm⟩
      · rintro ⟨_ | ⟨b,p⟩, h, k⟩
        · change a :: xs = u at h
          change [] = v at k
          subst u
          subst v
          simp [tails]
        · simp at k
    | cons b ys =>
      constructor
      · intro h
        simp only [tails, List.mem_cons, Prod.mk.injEq] at h
        rcases h with ⟨rfl,rfl⟩ | h
        · exact ⟨[],rfl,rfl⟩
        · split at h
          next hab =>
            obtain ⟨p,hx,hy⟩ := ih.mp h
            exact ⟨a :: p, by simp [hx], by simp [hy,hab]⟩
          next => simp at h
      · rintro ⟨p,h,k⟩
        cases p with
        | nil =>
          change a :: xs = u at h
          change b :: ys = v at k
          subst u
          subst v
          simp [tails]
        | cons c p =>
          simp only [List.cons_append, List.cons.injEq] at h k
          obtain ⟨rfl,h⟩ := h
          obtain ⟨rfl,k⟩ := k
          simp only [tails, if_pos rfl, List.mem_cons]
          exact Or.inr (ih.mpr ⟨p,h,k⟩)

/-- All possible pairs of removed and inserted streams for one contiguous edit. -/
def gaps (xs ys : List G) : List (List G × List G) :=
  (tails xs ys).bind fun (l,r) =>
    (tails l.reverse r.reverse).map fun (a,b) => (a.reverse,b.reverse)

theorem mem_gaps {xs ys a b : List G} :
    (a,b) ∈ gaps xs ys ↔ ∃ p s, xs = p ++ a ++ s ∧ ys = p ++ b ++ s := by
  constructor
  · intro h
    obtain ⟨⟨u,v⟩, hu, hv⟩ := List.mem_bind.mp h
    obtain ⟨⟨c,d⟩, hc, hh⟩ := List.mem_map.mp hv
    change (c.reverse,d.reverse) = (a,b) at hh
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj hh
    obtain ⟨p,hx,hy⟩ := mem_tails.mp hu
    obtain ⟨s,hs,ht⟩ := mem_tails.mp hc
    have hu' := congrArg List.reverse hs
    have hv' := congrArg List.reverse ht
    have hl : u = c.reverse ++ s.reverse := by simpa using hu'
    have hr : v = d.reverse ++ s.reverse := by simpa using hv'
    exact ⟨p,s.reverse,by simp [hx,hl], by simp [hy,hr]⟩
  · rintro ⟨p,s,rfl,rfl⟩
    apply List.mem_bind.mpr
    refine ⟨(a ++ s, b ++ s), mem_tails.mpr ⟨p,by simp,by simp⟩, ?_⟩
    apply List.mem_map.mpr
    exact ⟨(a.reverse,b.reverse),mem_tails.mpr ⟨s.reverse,by simp,by simp⟩,by simp⟩

/-- Checking the motor on these gaps decides exact surface reachability. -/
theorem writable_iff {motor : List G → List G → Prop} {xs ys : List G} :
    (∃ e ∈ gaps xs ys, motor e.1 e.2) ↔
    ∃ p a b s, xs = p ++ a ++ s ∧ ys = p ++ b ++ s ∧ motor a b := by
  constructor
  · rintro ⟨⟨a,b⟩,h,hm⟩
    obtain ⟨p,s,hx,hy⟩ := mem_gaps.mp h
    exact ⟨p,a,b,s,hx,hy,hm⟩
  · rintro ⟨p,a,b,s,hx,hy,hm⟩
    exact ⟨(a,b),mem_gaps.mpr ⟨p,s,hx,hy⟩,hm⟩

/-- A surname is expanded to a full pictured name. The shortest difference inserts
the forename; a motor allowed to copy only the whole title can still write the
answer by replacing the surname. The two operations are observationally identical. -/
theorem smallest_gap_can_miss_title_copy :
    let titleMotor := fun (old new : List Nat) => old = [2] ∧ new = [1,2]
    (∃ e ∈ gaps [2,3] [1,2,3], titleMotor e.1 e.2) ∧
      ([], [1]) ∈ gaps [2,3] [1,2,3] ∧ ¬ titleMotor [] [1] := by
  dsimp only
  refine ⟨?_, by decide, by decide⟩
  exact ⟨([2], [1,2]), by decide, rfl, rfl⟩

end IlmTheory.StandaloneEdit
