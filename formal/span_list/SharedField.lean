import Mathlib

namespace SharedField

variable {G N : Type} [DecidableEq N]

/-- A segmented printed question contains ordinary shapes and recognized names. -/
def rename (p : Equiv.Perm N) (q : List (G ⊕ N)) : List (G ⊕ N) :=
  q.map (Sum.map id p)

/-- A candidate's view records whether each name is the candidate. Without a
candidate, all names look alike. Ordinary ink and its order are preserved. -/
def view (target : Option N) (q : List (G ⊕ N)) : List (G ⊕ Bool) :=
  q.map (fun s => s.elim Sum.inl (fun n => Sum.inr (decide (target = some n))))

theorem view_rename (p : Equiv.Perm N) (target : Option N) (q : List (G ⊕ N)) :
    view (target.map p) (rename p q) = view target q := by
  unfold view rename
  rw [List.map_map]
  apply List.map_congr_left
  intro x _
  cases x with
  | inl g => rfl
  | inr n =>
    cases target with
    | none => rfl
    | some t => simp [Function.comp_def, p.injective.eq_iff]

/-- The scorer may be any trained function. This equality is conditional on the
segmentation of the optical names; it does not assume a correct chosen action. -/
theorem score_rename (f : List (G ⊕ Bool) → ℝ) (p : Equiv.Perm N)
    (target : Option N) (q : List (G ⊕ N)) :
    f (view (target.map p) (rename p q)) = f (view target q) := by
  rw [view_rename]

/-- A strict winner is transported even when its competitors include
nonstage operations (represented by fixed points of the permutation). -/
theorem unique_winner {A : Type} (p : Equiv.Perm A) (s t : A → ℝ) (a : A)
    (scores : ∀ i, t (p i) = s i) (winner : ∀ i, i ≠ a → s i < s a) :
    ∀ j, j ≠ p a → t j < t (p a) := by
  intro j different
  have h : p.symm j ≠ a := by
    intro eq
    apply different
    rw [← eq, p.apply_symm_apply]
  simpa [← scores] using winner (p.symm j) h

#print axioms view_rename
#print axioms score_rename
#print axioms unique_winner
end SharedField
