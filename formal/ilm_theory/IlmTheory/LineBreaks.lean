import Mathlib.Data.List.OfFn
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators

/-!
# Identifiability of the line breaks in a page of anonymous glyphs

Fix the optical substitutions. Between every two adjacent cells the detector
may begin a new line. A hard break inserts one extra glyph before the cell.
A page with two or more cells is specified by the first and last cell and
the list of interior cells. Either endpoint is allowed to equal the mark.
-/
namespace IlmTheory.LineBreaks

variable {A : Type*}

def gap (m : A) (b : Bool) (xs : List A) : List A :=
  if b then m :: xs else xs

/-- A flag precedes each interior glyph and also the last cell. Only flags
of length one more than the number of interior cells are admissible. -/
def body (m z : A) : List A → List Bool → List A
  | [], b :: _ => gap m b [z]
  | x :: xs, b :: bs => gap m b (x :: body m z xs bs)
  | _, [] => []

def page (m first last : A) (xs : List A) (bits : List Bool) : List A :=
  first :: body m last xs bits

def Distinct (m first last : A) (xs : List A) : Prop :=
  ∀ (p q : List Bool), p.length = xs.length + 1 → q.length = xs.length + 1 →
    page m first last xs p = page m first last xs q → p = q

theorem extra (m z : A) (xs : List A) (tail : List Bool) :
    body m z xs (true :: tail) = m :: body m z xs (false :: tail) := by
  cases xs <;> rfl

theorem recovered (m first last : A) (xs : List A) (clean : m ∉ xs) :
    Distinct m first last xs := by
  induction xs with
  | nil =>
    intro p q hp hq h
    obtain ⟨a, rfl⟩ := List.length_eq_one.mp hp
    obtain ⟨b, rfl⟩ := List.length_eq_one.mp hq
    cases a <;> cases b <;> simp_all [page, body, gap]
  | cons x xs ih =>
    have safe : m ≠ x := fun h => clean (by simp [h])
    have rest : m ∉ xs := fun h => clean (by simp [h])
    intro p q hp hq h
    cases p with
    | nil => simp at hp
    | cons a p =>
      cases q with
      | nil => simp at hq
      | cons b q =>
        have ep : p.length = xs.length + 1 := Nat.succ.inj hp
        have eq : q.length = xs.length + 1 := Nat.succ.inj hq
        have both : a = b ∧ body m last xs p = body m last xs q := by
          cases a <;> cases b <;> simp_all [page, body, gap, safe.symm]
        exact congrArg₂ List.cons both.1 (ih rest p q ep eq (congrArg (List.cons first) both.2))

/-- At a literal return mark, a break can migrate from one side to the other. -/
theorem two_layouts (m first last : A) (xs : List A) (bad : m ∈ xs) :
    ∃ p q : List Bool, p.length = xs.length + 1 ∧ q.length = xs.length + 1 ∧
      p ≠ q ∧ page m first last xs p = page m first last xs q := by
  induction xs with
  | nil => simp at bad
  | cons x xs ih =>
    rcases List.mem_cons.mp bad with same | later
    · subst x
      let a := List.replicate xs.length false
      refine ⟨true :: false :: a, false :: true :: a, ?_, ?_, ?_, ?_⟩
      · simp [a]
      · simp [a]
      · simp
      · simp [page, body, gap, extra]
    · obtain ⟨p,q,hp,hq,different,e⟩ := ih later
      refine ⟨false :: p, false :: q, ?_, ?_, ?_, ?_⟩
      · simp [hp]
      · simp [hq]
      · simp [different]
      · have eq : body m last xs p = body m last xs q := (List.cons.inj e).2
        simp [page, body, gap, eq]

theorem exact_criterion (m first last : A) (xs : List A) :
    Distinct m first last xs ↔ m ∉ xs := by
  constructor
  · intro separates bad
    obtain ⟨p,q,hp,hq,ne,h⟩ := two_layouts m first last xs bad
    exact ne (separates p q hp hq h)
  · exact recovered m first last xs

abbrev Layouts (xs : List A) := Fin (xs.length + 1) → Bool

/-- An injective representation of the layouts needs this many states. -/
theorem state_cost {B : Type*} [Fintype B] (xs : List A)
    (compress : Layouts xs → B) (h : Function.Injective compress) :
    2 ^ (xs.length + 1) ≤ Fintype.card B := by
  simpa [Layouts, Fintype.card_fun] using Fintype.card_le_of_injective compress h

theorem layout_injection (m first last : A) (xs : List A) (clean : m ∉ xs) :
    Function.Injective (fun f : Layouts xs => page m first last xs (List.ofFn f)) := by
  intro p q eq
  have h := recovered m first last xs clean _ _ (List.length_ofFn p) (List.length_ofFn q) eq
  exact List.ofFn_injective h

/-- Attainability at the input boundary. The desired answers may be
non-injective. This argument does not assume that optimization finds the map. -/
theorem readout_exists {B : Type*} (m first last : A) (xs : List A) (clean : m ∉ xs)
    (target : Layouts xs → B) :
    ∃ read : List A → B, ∀ p : Layouts xs, read (page m first last xs (List.ofFn p)) = target p := by
  let visible := fun p : Layouts xs => page m first last xs (List.ofFn p)
  have inverse : Function.LeftInverse (Function.invFun visible) visible :=
    Function.leftInverse_invFun (layout_injection m first last xs clean)
  exact ⟨fun s => target (Function.invFun visible s), fun p => congrArg target (inverse p)⟩

/-- A flat tape cannot support two distinct correct readings on this family. -/
theorem flat_ceiling {B : Type*} (first last : A) (xs : List A) (read : List A → B)
    (target : Layouts xs → B) (distinct : Function.Injective target) :
    Set.Subsingleton {p : Layouts xs | read (first :: xs ++ [last]) = target p} := by
  intro p hp q hq
  apply distinct
  exact Eq.trans (Eq.symm hp) hq

end IlmTheory.LineBreaks
