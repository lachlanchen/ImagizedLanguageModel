import Std

/-!
An atom is one exact optical glyph (for example a 32×32 bitmap). A word is
a nonempty list of atoms. Inventories are reusable, including repeated uses
of a single available glyph. Word boundaries are fixed by the target.
-/

namespace OpticalSpelling

universe u
variable {α : Type u}

structure Repertoire (α : Type u) where
  words : List (List α)
  glyphs : List α

/-- Both the page (including its headword) and the fixed atlas supply whole
words and their constituent glyphs. A smaller motor palette can be modeled
by changing only the second field. -/
def sourceAndBank (source bank : List (List α)) : Repertoire α :=
  ⟨source ++ bank, (source ++ bank).join⟩

/-- Emit exactly one available glyph per step, in order. -/
inductive Spells (motor : List α) : List α → Nat → Prop where
  | nil : Spells motor [] 0
  | emit {g w n} : g ∈ motor → Spells motor w n → Spells motor (g :: w) (n + 1)

theorem spells_iff {motor w : List α} {n : Nat} :
    Spells motor w n ↔ (∀ g ∈ w, g ∈ motor) ∧ n = w.length := by
  constructor
  · intro path
    induction path with
    | nil => simp
    | emit hg _ ih => simp_all
  · rintro ⟨available, rfl⟩
    induction w with
    | nil => exact .nil
    | cons g w ih =>
      exact .emit (available g (by simp))
        (ih (fun a ha => available a (List.mem_cons_of_mem _ ha)))

/-- Within one word the alternatives are a single whole-word copy and a
sequence of single-glyph emissions. Neither route writes an empty word. -/
inductive WordPath (r : Repertoire α) (w : List α) : Nat → Prop where
  | copy : w ≠ [] → w ∈ r.words → WordPath r w 1
  | spell {n} : w ≠ [] → Spells r.glyphs w n → WordPath r w n

def Covered (r : Repertoire α) (w : List α) : Prop :=
  w ≠ [] ∧ (w ∈ r.words ∨ ∀ g ∈ w, g ∈ r.glyphs)

theorem word_reachable_iff {r : Repertoire α} {w : List α} :
    (∃ n, WordPath r w n) ↔ Covered r w := by
  constructor
  · rintro ⟨n, path⟩
    cases path with
    | copy h hw => exact ⟨h, Or.inl hw⟩
    | spell h hs => exact ⟨h, Or.inr (spells_iff.mp hs).1⟩
  · rintro ⟨h, hw | hg⟩
    · exact ⟨1, .copy h hw⟩
    · exact ⟨w.length, .spell h (spells_iff.mpr ⟨hg, rfl⟩)⟩

/-- A sequence concatenates complete word paths without moving a word break. -/
inductive WordPaths (r : Repertoire α) : List (List α) → Nat → Prop where
  | nil : WordPaths r [] 0
  | cons {w ws m n} : WordPath r w m → WordPaths r ws n → WordPaths r (w :: ws) (m + n)

/-- Layout charges the same number of word/sentence separators and stop
actions to every path for this target. Either rendered or free separators
can be represented by the choice of the fixed charge. -/
def Complete (r : Repertoire α) (ws : List (List α)) (fixed total : Nat) : Prop :=
  ∃ n, WordPaths r ws n ∧ total = n + fixed

theorem sequence_reachable_iff {r : Repertoire α} {ws : List (List α)} (fixed : Nat) :
    (∃ total, Complete r ws fixed total) ↔ ∀ w ∈ ws, Covered r w := by
  constructor
  · rintro ⟨_, n, paths, rfl⟩
    induction paths with
    | nil => simp
    | cons head _ ih =>
      exact List.forall_mem_cons.mpr ⟨word_reachable_iff.mp ⟨_, head⟩, ih⟩
  · intro coverage
    suffices h : ∃ n, WordPaths r ws n by
      obtain ⟨n, paths⟩ := h
      exact ⟨n + fixed, n, paths, rfl⟩
    induction ws with
    | nil => exact ⟨0, .nil⟩
    | cons w ws ih =>
      obtain ⟨head, tail⟩ := List.forall_mem_cons.mp coverage
      obtain ⟨m, hm⟩ := word_reachable_iff.mpr head
      obtain ⟨n, hn⟩ := ih tail
      exact ⟨m + n, .cons hm hn⟩

/-- With the full motor palette, every copyable word already has all its
glyphs available. The copy route can still reduce the number of actions. -/
theorem source_bank_reachable_iff (source bank target : List (List α)) (fixed : Nat) :
    (∃ total, Complete (sourceAndBank source bank) target fixed total) ↔
      ∀ w ∈ target, w ≠ [] ∧ ∀ g ∈ w, ∃ v ∈ source ++ bank, g ∈ v := by
  rw [sequence_reachable_iff]
  constructor
  · intro h w hw
    obtain ⟨ne, copy | spell⟩ := h w hw
    · exact ⟨ne, fun g hg => ⟨w, copy, hg⟩⟩
    · exact ⟨ne, fun g hg => List.mem_join.mp (spell g hg)⟩
  · intro h w hw
    obtain ⟨ne, glyphs⟩ := h w hw
    exact ⟨ne, Or.inr (fun g hg => List.mem_join.mpr (glyphs g hg))⟩

section Cost

variable [DecidableEq α]

/-- This numerical candidate is a minimum only for reachable targets. -/
def wordCost (r : Repertoire α) (w : List α) : Nat :=
  if w ∈ r.words then 1 else w.length

theorem word_lower_bound {r : Repertoire α} {w : List α} {n : Nat}
    (path : WordPath r w n) : wordCost r w ≤ n := by
  cases path with
  | copy _ hw => simp [wordCost, hw]
  | spell ne hs =>
    obtain ⟨_, rfl⟩ := spells_iff.mp hs
    cases w with
    | nil => exact (ne rfl).elim
    | cons g w => simp only [wordCost, List.length_cons]; split <;> omega

theorem word_minimum {r : Repertoire α} {w : List α} (h : Covered r w) :
    WordPath r w (wordCost r w) ∧ ∀ n, WordPath r w n → wordCost r w ≤ n := by
  refine ⟨?_, fun _ => word_lower_bound⟩
  by_cases hw : w ∈ r.words
  · simpa [wordCost, hw] using WordPath.copy h.1 hw
  · have hs := spells_iff.mpr ⟨h.2.resolve_left hw, rfl⟩
    simpa [wordCost, hw] using WordPath.spell h.1 hs

def contentCost (r : Repertoire α) : List (List α) → Nat
  | [] => 0
  | w :: ws => wordCost r w + contentCost r ws

theorem sequence_minimum {r : Repertoire α} {ws : List (List α)} (fixed : Nat)
    (h : ∀ w ∈ ws, Covered r w) :
    Complete r ws fixed (contentCost r ws + fixed) ∧
      ∀ total, Complete r ws fixed total → contentCost r ws + fixed ≤ total := by
  constructor
  · refine ⟨contentCost r ws, ?_, rfl⟩
    induction ws with
    | nil => exact .nil
    | cons w ws ih =>
      obtain ⟨head, tail⟩ := List.forall_mem_cons.mp h
      exact WordPaths.cons (word_minimum head).1 (ih tail)
  · rintro _ ⟨n, paths, rfl⟩
    apply Nat.add_le_add_right
    clear h
    induction paths with
    | nil => exact Nat.le_refl 0
    | cons head _ ih => exact Nat.add_le_add (word_lower_bound head) ih

/-- An oracle can finish within a specified action budget exactly under
per-word coverage and the additive budget inequality. -/
theorem budget_iff {r : Repertoire α} {ws : List (List α)} {fixed budget : Nat} :
    (∃ total, Complete r ws fixed total ∧ total ≤ budget) ↔
      (∀ w ∈ ws, Covered r w) ∧ contentCost r ws + fixed ≤ budget := by
  constructor
  · rintro ⟨total, path, hle⟩
    have h := (sequence_reachable_iff fixed).mp ⟨total, path⟩
    exact ⟨h, Nat.le_trans ((sequence_minimum fixed h).2 total path) hle⟩
  · rintro ⟨h, hle⟩
    exact ⟨_, (sequence_minimum fixed h).1, hle⟩

end Cost
end OpticalSpelling

#print axioms OpticalSpelling.spells_iff
#print axioms OpticalSpelling.word_reachable_iff
#print axioms OpticalSpelling.sequence_reachable_iff
#print axioms OpticalSpelling.source_bank_reachable_iff
#print axioms OpticalSpelling.word_lower_bound
#print axioms OpticalSpelling.word_minimum
#print axioms OpticalSpelling.sequence_minimum
#print axioms OpticalSpelling.budget_iff
