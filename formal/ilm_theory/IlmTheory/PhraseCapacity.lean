import Mathlib.Data.List.Infix
import Mathlib.Tactic

/-! # Exact source-conditioned phrase capacity

A cursor counts *remaining* Egyptian words, so legal edges strictly decrease it.
An action is identified by its destination and German slots; the current cursor
is implicit. FIT provenance and ranking scores do not change action identity.
-/

namespace IlmTheory.PhraseCapacity

abbrev Edge (α : Type) := Nat × List α
abbrev Graph (α : Type) := Nat → List (Edge α)

inductive Cover (g : Graph α) : Nat → List (Edge α) → Prop where
  | done : Cover g 0 []
  | step {i e p} : e ∈ g i → e.1 < i → Cover g e.1 p → Cover g i (e :: p)

private theorem nil_cover {g : Graph α} : Cover g i [] ↔ i = 0 := by
  constructor
  · intro h; cases h; rfl
  · rintro rfl; exact .done

private theorem cons_cover {g : Graph α} {e : Edge α} :
    Cover g i (e :: p) ↔ e ∈ g i ∧ e.1 < i ∧ Cover g e.1 p := by
  constructor
  · intro h; cases h with | step h₁ h₂ h₃ => exact ⟨h₁,h₂,h₃⟩
  · rintro ⟨h₁,h₂,h₃⟩; exact .step h₁ h₂ h₃

/-- A bottom-up table of reachable target suffixes. Row zero admits only the
empty suffix. Each new row reads only previously built rows; a silent edge
can retain the same target suffix while consuming Egyptian input. -/
def rows [DecidableEq β] (g : Graph α) (paint : Edge α → List β) (ys : List β) :
    Nat → Nat → List (List β)
  | 0 => fun i => if i = 0 then [[]] else []
  | n + 1 =>
    let prev := rows g paint ys n
    let row := ys.tails.filter fun s => (g (n + 1)).any fun e =>
      decide (e.1 < n + 1) && (prev e.1).any fun t => s == paint e ++ t
    fun i => if i = n + 1 then row else prev i

/-- Every table entry has a complete source derivation and every such derivation
whose output is the queried suffix contributes an entry. -/
theorem phrase_row_iff [DecidableEq β] (g : Graph α) (paint : Edge α → List β)
    (ys : List β) (n i : Nat) (hi : i ≤ n) (s : List β) (hs : s ∈ ys.tails) :
    s ∈ rows g paint ys n i ↔ ∃ p, Cover g i p ∧ p.bind paint = s := by
  induction n generalizing i s with
  | zero =>
    have : i = 0 := by omega
    subst i
    simp only [rows, if_pos rfl, if_true, List.mem_singleton]
    constructor
    · rintro rfl; exact ⟨[], .done, rfl⟩
    · rintro ⟨p, hp, rfl⟩
      cases hp with
      | done => rfl
      | step _ hlt _ => omega
  | succ n ih =>
    by_cases eq : i = n + 1
    · subst i
      simp only [rows, if_pos rfl, List.mem_filter, hs, true_and, List.any_eq_true,
        Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
      constructor
      · rintro ⟨e, he, hlt, t, ht, rfl⟩
        have ht' : t ∈ ys.tails := by
          obtain ⟨a, ha⟩ := (List.mem_tails _ _).mp hs
          exact (List.mem_tails _ _).mpr ⟨a ++ paint e, by simpa [List.append_assoc] using ha⟩
        obtain ⟨p, hp, rfl⟩ := (ih _ (by omega) _ ht').mp ht
        exact ⟨e :: p, .step he hlt hp, rfl⟩
      · rintro ⟨p, hp, rfl⟩
        cases hp with
        | step he hlt tail =>
          rename_i e rest
          have ht : rest.bind paint ∈ ys.tails := by
            obtain ⟨a, ha⟩ := (List.mem_tails _ _).mp hs
            exact (List.mem_tails _ _).mpr ⟨a ++ paint e, by simpa [List.append_assoc] using ha⟩
          exact ⟨e, he, hlt, rest.bind paint, (ih _ (by omega) _ ht).mpr ⟨_, tail, rfl⟩, rfl⟩
    · simpa only [rows, if_neg eq] using ih i (by omega) s hs

def accepts [DecidableEq β] (g : Graph α) (paint : Edge α → List β)
    (n : Nat) (ys : List β) : Bool :=
  decide (ys ∈ rows g paint ys n n)

/-- Whole-source whole-target decision, allowing arbitrary alternative coverings. -/
theorem phrase_accepts_iff [DecidableEq β] (g : Graph α) (paint : Edge α → List β)
    (n : Nat) (ys : List β) :
    accepts g paint n ys = true ↔ ∃ p, Cover g n p ∧ p.bind paint = ys := by
  simpa [accepts] using phrase_row_iff g paint ys n n (le_refl n) ys
    ((List.mem_tails _ _).mpr ⟨[], rfl⟩)

def shared [DecidableEq α] (g h : Graph α) : Graph α :=
  fun i => (g i).filter fun e => decide (e ∈ h i)

/-- Pointwise intersection recognizes precisely the *same* complete action path
in both modes, even if the two retained FIT addresses differ. -/
theorem shared_phrase_cover_iff [DecidableEq α] (g h : Graph α) (n : Nat) (p : List (Edge α)) :
    Cover (shared g h) n p ↔ Cover g n p ∧ Cover h n p := by
  induction p generalizing n with
  | nil => simp [nil_cover]
  | cons e p ih =>
    simp only [cons_cover, shared, List.mem_filter, decide_eq_true_eq, ih]
    tauto

/-- Coinciding pixels with different derivations cannot substitute for a common
witness. A one-span action and two singleton actions both emit 4,5. -/
theorem distinct_phrase_covers_same_slots :
    let g : Graph Nat := fun n => if n = 2 then [(0, [4,5])] else []
    let h : Graph Nat := fun n => if n = 2 then [(1,[4])] else if n = 1 then [(0,[5])] else []
    accepts g Prod.snd 2 [4,5] ∧ accepts h Prod.snd 2 [4,5] ∧
      accepts (shared g h) Prod.snd 2 [4,5] = false := by decide

def canFinish (g : Graph α) (n : Nat) : Bool :=
  accepts g (fun _ => ([] : List Unit)) n []

/-- Compiling every edge to a silent action decides source coverage alone. -/
theorem phrase_can_finish_iff (g : Graph α) (n : Nat) :
    canFinish g n = true ↔ ∃ p, Cover g n p := by
  have hempty (p : List (Edge α)) : p.bind (fun _ => ([] : List Unit)) = [] := by
    induction p <;> simp_all
  simp [canFinish, phrase_accepts_iff, hempty]

def nearestEnabled (g : Graph α) (n : Nat) : Bool :=
  decide (n ≠ 0) && !(canFinish g n)

/-- Erasing all German actions reuses the same verified decision as a source
coverage gate. Nearest is available exactly for nonblank, uncovered input. -/
theorem nearest_enabled_iff_no_cover (g : Graph α) (n : Nat) :
    nearestEnabled g n = true ↔ n ≠ 0 ∧ ¬ ∃ p, Cover g n p := by
  simp [nearestEnabled, Bool.eq_false_iff, phrase_can_finish_iff]

/-- Removing every edge whose destination cannot finish preserves exactly the
same complete paths, including all deletion-only continuations. -/
theorem discard_dead_phrase_edges (g : Graph α) (n : Nat) (p : List (Edge α)) :
    Cover (fun i => (g i).filter fun e => canFinish g e.1) n p ↔ Cover g n p := by
  induction p generalizing n with
  | nil => simp only [nil_cover]
  | cons e p ih =>
    simp only [cons_cover, List.mem_filter, phrase_can_finish_iff, ih]
    constructor
    · rintro ⟨⟨edge, _⟩, advance, tail⟩; exact ⟨edge, advance, tail⟩
    · rintro ⟨edge, advance, tail⟩; exact ⟨⟨edge, p, tail⟩, advance, tail⟩

/-- Any witness for a target missed by the shared graph must use a step that
the other arm cannot follow along that very derivation. -/
theorem exclusive_phrase_derivation [DecidableEq α] {g h : Graph α} {n : Nat}
    {p : List (Edge α)} (hg : Cover g n p)
    (miss : accepts (shared g h) Prod.snd n (p.bind Prod.snd) = false) : ¬ Cover h n p := by
  intro hh
  have yes := (phrase_accepts_iff (shared g h) Prod.snd n (p.bind Prod.snd)).mpr
    ⟨p, (shared_phrase_cover_iff _ _ _ _).mpr ⟨hg, hh⟩, rfl⟩
  simp [miss] at yes

/-- Add a leading separator to every word. This serialization composes by
ordinary concatenation, including null phrases and empty interior word slots. -/
def slotCode (words : List (List α)) : List (Option α) :=
  words.bind fun w => none :: w.map some

private def uncode : List (Option α) → List α × List (List α)
  | [] => ([], [])
  | none :: xs => let (head, tail) := uncode xs; ([], head :: tail)
  | some a :: xs => let (head, tail) := uncode xs; (a :: head, tail)

private theorem uncode_word (w : List α) (s : List (Option α)) :
    uncode (w.map some ++ s) = (w ++ (uncode s).1, (uncode s).2) := by
  induction w with
  | nil => simp
  | cons a w ih => simp [uncode, ih]

private theorem uncode_slots (ws : List (List α)) : uncode (slotCode ws) = ([], ws) := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    change uncode (none :: (w.map some ++ slotCode ws)) = ([], w :: ws)
    simp [uncode, uncode_word, ih]

/-- Slot lists can be used as targets instead of raster cells: the framed
serialization has a left inverse. The caller authenticates the tile alphabet. -/
theorem slot_code_injective : Function.Injective (@slotCode α) := by
  intro a b eq
  have h := congrArg uncode eq
  simpa [uncode_slots] using h

/-- The compiled slot transition also agrees with per-edge cell emission. -/
theorem slot_code_of_phrase_path (p : List (Edge (List α))) :
    slotCode (p.bind Prod.snd) = p.bind (fun e => slotCode e.2) := by
  induction p with
  | nil => rfl
  | cons e p ih => simpa [slotCode, List.bind_append] using ih

/-- The white one-pixel sentinel has a different width from any legal nonempty
ink strip. For the latter, dropping the artificial first separator gives the
motor's physical join. Non-null retained phrases always contain ink. -/
def nativeStrip : List (List α) → Option (List (Option α))
  | [] => none
  | w :: ws => some (w.map some ++ slotCode ws)

/-- Equality of these native strips is equivalent to equality of the slot lists,
including repeated whites, on the motor domain of empty or ink-bearing paths. -/
theorem native_phrase_strip_injective : Function.Injective (@nativeStrip α) := by
  intro a b h
  cases a with
  | nil => cases b <;> simp_all [nativeStrip]
  | cons x xs =>
    cases b with
    | nil => simp [nativeStrip] at h
    | cons y ys =>
      apply slot_code_injective
      exact congrArg (none :: ·) (Option.some.inj h)

/-- Compiler rewrite: the slot-level table decides equality to the native
strip without painting every candidate covering. Silent edges remain legal. -/
theorem accepts_iff_native_phrase_strip [DecidableEq α] (g : Graph (List α))
    (n : Nat) (target : List (List α)) :
    accepts g Prod.snd n target = true ↔
      ∃ p, Cover g n p ∧ nativeStrip (p.bind Prod.snd) = nativeStrip target := by
  simp only [phrase_accepts_iff, native_phrase_strip_injective.eq_iff]

/-- A retained phrase is silent or contains an ink-bearing word. Repeated
empty slots are permitted anywhere around such a word. -/
def InkOrNull (ws : List (List α)) : Prop :=
  ws = [] ∨ ∃ w ∈ ws, w ≠ []

/-- Actual all-white motor convention, including inputs outside the retained repertoire. -/
def emittedStrip (ws : List (List α)) : Option (List (Option α)) :=
  if ws.any (fun w => !w.isEmpty) then nativeStrip ws else none

private theorem admitted_strip {ws : List (List α)} (h : InkOrNull ws) :
    emittedStrip ws = nativeStrip ws := by
  rcases h with rfl | ⟨w, hw, ink⟩
  · rfl
  · have yes : ws.any (fun w => !w.isEmpty) = true := by
      apply List.any_eq_true.mpr
      refine ⟨w, hw, ?_⟩
      cases w <;> simp_all
    simp [emittedStrip, yes]

private theorem admitted_path {g : Graph (List α)} (hg : ∀ i e, e ∈ g i → InkOrNull e.2)
    {n p} (hp : Cover g n p) : InkOrNull (p.bind Prod.snd) := by
  induction hp with
  | done => exact Or.inl rfl
  | @step i e p he _ _ ih =>
    rcases hg i e he with silent | ⟨w, hw, ink⟩
    · simpa [List.bind, silent] using ih
    · exact Or.inr ⟨w, List.mem_append_left _ hw, ink⟩

/-- Exact compiler law for the motor that collapses all-white output to its
one-pixel sentinel. Edge admission and target canonicalization are explicit. -/
theorem phrase_table_iff_actual_strip [DecidableEq α] (g : Graph (List α))
    (hg : ∀ i e, e ∈ g i → InkOrNull e.2) (n : Nat) (target : List (List α))
    (ht : InkOrNull target) :
    accepts g Prod.snd n target = true ↔
      ∃ p, Cover g n p ∧ emittedStrip (p.bind Prod.snd) = emittedStrip target := by
  rw [accepts_iff_native_phrase_strip, admitted_strip ht]
  constructor <;> rintro ⟨p, hp, eq⟩ <;> refine ⟨p, hp, ?_⟩
  · rw [admitted_strip (admitted_path hg hp)]
    exact eq
  · rwa [admitted_strip (admitted_path hg hp)] at eq

def motorAccepts [DecidableEq α] (g : Graph α) (n : Nat) (nearest target : List α) : Bool :=
  if n = 0 then decide (target = [])
  else if nearestEnabled g n then decide (target = nearest)
  else accepts g Prod.snd n target

/-- Exact nonblank dispatch. A feasible graph suppresses fallback even when its
nearest template would exactly match a target that the phrase table misses. -/
theorem nonblank_phrase_dispatch [DecidableEq α] (g : Graph α) {n : Nat} (hn : n ≠ 0)
    (nearest target : List α) :
    motorAccepts g n nearest target = true ↔
      (∃ p, Cover g n p ∧ p.bind Prod.snd = target) ∨
      ((¬ ∃ p, Cover g n p) ∧ target = nearest) := by
  classical
  by_cases covered : ∃ p, Cover g n p
  · have off : nearestEnabled g n = false := by
      simpa [Bool.eq_false_iff, nearest_enabled_iff_no_cover, hn] using covered
    simp [motorAccepts, hn, off, phrase_accepts_iff, covered]
  · have enabled := (nearest_enabled_iff_no_cover g n).mpr ⟨hn, covered⟩
    have impossible : ¬ ∃ p, Cover g n p ∧ p.bind Prod.snd = target :=
      fun ⟨p, hp, _⟩ => covered ⟨p, hp⟩
    simp [motorAccepts, hn, enabled, covered, impossible]

end IlmTheory.PhraseCapacity
