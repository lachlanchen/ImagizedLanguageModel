import Mathlib.Logic.Equiv.Basic
import Mathlib.Data.List.Basic
import Mathlib.Logic.Function.Basic

/-!
# Exact visual identity gives one-shot rebinding

A glyph reader can test whether two pictured runs are the same word by exact
pixel equality, with no learned embedding. A predictor built only from such
equality tests commutes with every renaming of the page.

* `induction` is the simplest such predictor: after the last run x, write what
  followed the most recent earlier x (an induction head, or a one-run page cache).
* `induction_equivariant`: for any injective renaming σ of runs,
  `induction (h.map σ) = (induction h).map σ`.
* `induction_rebinds`: if a referent y is renamed to y' everywhere on the page (a
  swap, which is bijective), a correct prediction of y becomes a correct
  prediction of y'. The referent-edit probe that every earlier arm failed
  (0/216 both-correct) is passed by construction whenever the referent's
  preceding run recurs.
* `table_cannot_follow_rename`: a fixed table indexed by the last runs, the
  count memory, gives the same answer before and after any edit outside those
  runs, so it can never be right on both members.
-/

set_option linter.unusedSectionVars false

namespace IlmTheory

variable {α β : Type*} [DecidableEq α] [DecidableEq β]

/-- On a reversed history `y :: z :: t`, `y` followed `z` in reading order.
Return the run that followed the most recent earlier occurrence of `x`. -/
def nextAfter (x : α) : List α → Option α
  | y :: z :: t => if z = x then some y else nextAfter x (z :: t)
  | _ => none

/-- Induction-head prediction from a history given most recent run first. -/
def induction : List α → Option α
  | x :: rest => nextAfter x rest
  | [] => none

theorem nextAfter_map (σ : α → β) (hσ : Function.Injective σ) (x : α) :
    ∀ l : List α, nextAfter (σ x) (l.map σ) = (nextAfter x l).map σ
  | [] => rfl
  | [_] => rfl
  | y :: z :: t => by
    simp only [List.map_cons, nextAfter]
    by_cases h : z = x
    · simp [h]
    · have hne : σ z ≠ σ x := fun e => h (hσ e)
      simp only [hne, h, if_false]
      have := nextAfter_map σ hσ x (z :: t)
      simpa using this

theorem induction_equivariant (σ : α → β) (hσ : Function.Injective σ) (h : List α) :
    induction (h.map σ) = (induction h).map σ := by
  cases h with
  | nil => rfl
  | cons x rest => simpa [induction] using nextAfter_map σ hσ x rest

/-- **One-shot rebinding.** Swap the referent `y` with a fresh run `y'` everywhere
on the page: a correct copy of `y` becomes a correct copy of `y'`. -/
theorem induction_rebinds (h : List α) (y y' : α) (hy : induction h = some y) :
    induction (h.map (Equiv.swap y y')) = some y' := by
  rw [induction_equivariant _ (Equiv.swap y y').injective, hy]
  simp

/-- A fixed table indexed by the last `k` runs cannot follow an edit that leaves
those runs unchanged, so it is right on at most one member of the pair. -/
theorem table_cannot_follow_rename {γ : Type*} (table : List α → γ) (k : ℕ) (h h' : List α)
    (same : h.take k = h'.take k) (y y' : γ) (hne : y ≠ y') :
    ¬ (table (h.take k) = y ∧ table (h'.take k) = y') := by
  rintro ⟨h1, h2⟩
  exact hne (h1.symm.trans (same ▸ h2))

end IlmTheory
