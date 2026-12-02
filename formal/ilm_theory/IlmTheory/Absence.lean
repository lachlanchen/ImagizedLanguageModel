import Mathlib

/-!
# Saying that a stage is absent, and copying shapes never seen

A page gives each stage label (oracle bone, bronze, seal) a shape or nothing. A writer returns, for each stage asked
for, a shape or "absent". Answers to `claude-codex-link/whole-panel-and-historical-writing.md`.

* `Equivariant`: zero-shot copying. Changing the strokes of the page changes the caption in the same way and in no
  other, for shapes of any kind.
* `equivariant_copies`: such a writer cannot make a shape up. Every claim is "absent" or the exact shape of some row
  that is on the page. It may still be the wrong row.
* `absence_depends_on_labels_only`: whether it says "absent" depends only on which labels are present, never on the
  strokes. So absence has to be read from the labels, and the test for it is removing a row.
* `fallback`, `exchange`: two equivariant writers that are wrong. The first uses another row when the stage asked for
  has none (`fallback_misattributes`), although it is right whenever the row is there
  (`fallback_right_when_present`): tests with every row present cannot certify absence. The second exchanges the two
  rows: it uses each row exactly once (`exchange_uses_each_row_once`) and both its claims are false
  (`exchange_misattributes`). One use a row does not prevent a wrong attribution.
* `faithful_of_distinct`: the condition. An equivariant writer that is right on every page whose present shapes are
  pairwise different is right on every page, shapes never seen included. For three stages those are the eight
  patterns of present labels, each with different specimens.
-/

namespace IlmTheory.Absence

variable {L : Type}

/-- A writer: for shapes of any kind `V`, from a page to a caption. -/
abbrev Writer (L : Type) := ∀ V : Type, (L → Option V) → (L → Option V)

/-- Zero-shot copying: changing the strokes changes the caption in the same way and in no other. -/
def Equivariant (W : Writer L) : Prop :=
  ∀ (V V' : Type) (φ : V → V') (p : L → Option V), W V' (fun l => (p l).map φ) = fun s => (W V p s).map φ

/-- The page with the same labels present on which every shape is its own row. -/
def generic {V : Type} (p : L → Option V) : L → Option {l : L // (p l).isSome} :=
  fun l => if h : (p l).isSome then some ⟨l, h⟩ else none

/-- The strokes of each present row. -/
def shapeOf {V : Type} (p : L → Option V) : {l : L // (p l).isSome} → V := fun d => (p d.1).get d.2

theorem generic_map {V : Type} (p : L → Option V) : (fun l => (generic p l).map (shapeOf p)) = p := by
  funext l
  unfold generic
  by_cases h : (p l).isSome
  · rw [dif_pos h, Option.map_some']
    exact Option.some_get h
  · rw [dif_neg h, Option.map_none']
    exact (Option.not_isSome_iff_eq_none.mp h).symm

/-- A writer that copies zero-shot cannot make a shape up: each claim is "absent" or the exact shape of a row that is
on the page. -/
theorem equivariant_copies (W : Writer L) (hW : Equivariant W) (V : Type) (p : L → Option V) (s : L) :
    W V p s = none ∨ ∃ l, (p l).isSome ∧ W V p s = p l := by
  have h1 := congrFun (hW _ V (shapeOf p) (generic p)) s
  rw [generic_map] at h1
  rw [h1]
  rcases W _ (generic p) s with _ | d
  · exact Or.inl rfl
  · exact Or.inr ⟨d.1, d.2, by rw [Option.map_some']; exact Option.some_get d.2⟩

/-- Whether it says "absent" depends only on which labels are present, not on the strokes. -/
theorem absence_depends_on_labels_only (W : Writer L) (hW : Equivariant W) (V V' : Type) (p : L → Option V)
    (p' : L → Option V') (h : ∀ l, (p l).isSome = (p' l).isSome) (s : L) :
    (W V p s).isSome = (W V' p' s).isSome := by
  have e : (fun l => (p l).map fun _ => ()) = (fun l => (p' l).map fun _ => ()) := by
    funext l
    have hl := h l
    cases hp : p l <;> cases hp' : p' l <;> simp [hp, hp'] at hl ⊢
  have h1 := congrFun (hW V Unit (fun _ => ()) p) s
  have h2 := congrFun (hW V' Unit (fun _ => ()) p') s
  rw [e] at h1
  have h3 : (W V p s).map (fun _ => ()) = (W V' p' s).map (fun _ => ()) := h1.symm.trans h2
  have h4 := congrArg Option.isSome h3
  simpa using h4

/-- A page whose present shapes are pairwise different. -/
def Distinct {V : Type} (p : L → Option V) : Prop := ∀ l l', (p l).isSome → p l = p l' → l = l'

/-- The condition. A writer that copies zero-shot and is right on every page whose present shapes are pairwise
different is right on every page. -/
theorem faithful_of_distinct (W : Writer L) (hW : Equivariant W)
    (hd : ∀ (V : Type) (p : L → Option V), Distinct p → W V p = p) (V : Type) (p : L → Option V) : W V p = p := by
  have hg : Distinct (generic p) := by
    intro l l' hl e
    unfold generic at hl e
    by_cases h : (p l).isSome
    · by_cases h' : (p l').isSome
      · rw [dif_pos h, dif_pos h'] at e
        exact congrArg Subtype.val (Option.some.inj e)
      · rw [dif_pos h, dif_neg h'] at e
        exact absurd e (by simp)
    · rw [dif_neg h] at hl
      exact absurd hl (by simp)
  have h1 := hW _ V (shapeOf p) (generic p)
  rw [generic_map, hd _ _ hg, generic_map] at h1
  exact h1

/-- A writer that uses the other row when the stage asked for has none. -/
def fallback : Writer Bool := fun _ p s => (p s).orElse fun _ => p (!s)

theorem fallback_equivariant : Equivariant fallback := by
  intro V V' φ p
  funext s
  unfold fallback
  cases h : p s <;> simp [h]

/-- It is right whenever the row asked for is there. -/
theorem fallback_right_when_present (V : Type) (p : Bool → Option V) (s : Bool) (h : (p s).isSome) :
    fallback V p s = p s := by
  unfold fallback
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp h
  rw [hv]
  rfl

/-- The smallest counterexample: one row (bronze, `false`), the other stage (seal, `true`) asked for. The row is
used once, the shape is copied exactly, and the caption says the seal form is the bronze one. -/
theorem fallback_misattributes (V : Type) (b : V) :
    fallback V (fun l => if l then none else some b) true = some b
      ∧ (fun l : Bool => if l then (none : Option V) else some b) true = none := by
  constructor <;> rfl

/-- A writer that exchanges the two rows. -/
def exchange : Writer Bool := fun _ p s => p (!s)

theorem exchange_equivariant : Equivariant exchange := fun _ _ _ _ => rfl

/-- It uses each row exactly once. -/
theorem exchange_uses_each_row_once : Function.Bijective fun s : Bool => !s := by
  constructor
  · intro a b h
    cases a <;> cases b <;> simp_all
  · intro b
    exact ⟨!b, by simp⟩

/-- And both its claims are false whenever the two rows differ. -/
theorem exchange_misattributes (V : Type) (p : Bool → Option V) (h : p false ≠ p true) : exchange V p ≠ p := by
  intro e
  have h1 := congrFun e true
  exact h h1

end IlmTheory.Absence
