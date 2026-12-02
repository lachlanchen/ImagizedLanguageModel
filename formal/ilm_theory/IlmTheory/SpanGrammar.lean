import Mathlib.Data.List.Basic

/-! # Whole-source recognition and transport for one synchronous span rule

An element of `α` denotes one word image (a block of physical glyphs). Equality compares
images. Captures are numbered from zero in source order. Clause plans may use a capture
in either clause, more than once, or omit it. -/

namespace IlmTheory.SpanGrammar

variable {α : Type}

inductive Input (α : Type) where
  | lit (image : α)
  | span
  deriving DecidableEq

inductive Output (α : Type) where
  | lit (image : α)
  | copy (slot : Nat)
  deriving DecidableEq

abbrev Captures (α : Type) := List (List α)

/-- All whole-page parses, in increasing width order at each wildcard. Each span consumes
at least one word. A leftover suffix rejects the parse. -/
def parses [DecidableEq α] : List (Input α) → List α → List (Captures α)
  | [], [] => [[]]
  | [], _ :: _ => []
  | .lit _ :: _, [] => []
  | .lit a :: p, w :: ws => if w = a then parses p ws else []
  | .span :: p, ws => (List.range' 1 ws.length).bind fun k =>
      (parses p (ws.drop k)).map ((ws.take k) :: ·)

/-- Assemble a page from the literals and the successive nonempty captures.
The lengths of the captures are unconstrained. -/
inductive Expansion : List (Input α) → Captures α → List α → Prop where
  | done : Expansion [] [] []
  | literal (a : α) : Expansion p env ws → Expansion (.lit a :: p) env (a :: ws)
  | capture (a : α) (block : List α) : Expansion p env ws →
      Expansion (.span :: p) ((a :: block) :: env) ((a :: block) ++ ws)

/-- Every such assembly is discovered, including assignments of previously unseen widths. -/
theorem Expansion.mem_parses [DecidableEq α] {p : List (Input α)} {env : Captures α}
    {ws : List α} (assembly : Expansion p env ws) : env ∈ parses p ws := by
  induction assembly with
  | done => simp [parses]
  | literal a _ ih => simpa [parses] using ih
  | @capture p env ws a block _ ih =>
    apply List.mem_bind.mpr
    refine ⟨(a :: block).length, List.mem_range'.mpr ⟨block.length, ?_, by simp; omega⟩,
      List.mem_map.mpr ⟨env, ?_, ?_⟩⟩
    · simp; omega
    · simpa using ih
    · simp

/-- The recognizer enumerates precisely the whole-source segmentations. -/
theorem mem_parses_iff [DecidableEq α] (p : List (Input α)) (env : Captures α) (ws : List α) :
    env ∈ parses p ws ↔ Expansion p env ws := by
  refine ⟨?_, Expansion.mem_parses⟩
  induction p generalizing env ws with
  | nil =>
    cases ws with
    | nil => intro h; simp [parses] at h; subst env; exact .done
    | cons => simp [parses]
  | cons atom p ih =>
    cases atom with
    | lit a =>
      cases ws with
      | nil => simp [parses]
      | cons w ws =>
        by_cases eq : w = a
        · subst w
          intro h
          exact .literal _ (ih _ _ (by simpa [parses] using h))
        · simp [parses, eq]
    | span =>
      intro h
      obtain ⟨k, hk, member⟩ := List.mem_bind.mp h
      obtain ⟨tail, ht, rfl⟩ := List.mem_map.mp member
      obtain ⟨i, hi, rfl⟩ := List.mem_range'.mp hk
      cases ws with
      | nil => simp at hi
      | cons w ws =>
        have htail := ih _ _ ht
        have split := Expansion.capture w (ws.take i) htail
        simpa [Nat.add_comm 1, List.take_succ_cons, List.drop_succ_cons] using split

/-- The recoding preserves and reflects equality to each literal anchor in this rule. -/
def PreservesAnchors (f : α → α) (p : List (Input α)) : Prop :=
  ∀ a, Input.lit a ∈ p → ∀ w, (f w = a ↔ w = a)

theorem anchors_of_injective {f : α → α} (inj : Function.Injective f)
    {p : List (Input α)} (fixes : ∀ a, Input.lit a ∈ p → f a = a) : PreservesAnchors f p := by
  intro a ha w
  rw [← fixes a ha, inj.eq_iff, fixes a ha]

/-- The complete parse list transports pointwise, including the empty and ambiguous cases.
The hypothesis only concerns input anchors. Recoding may merge two other word images. -/
theorem parses_map [DecidableEq α] (f : α → α) (p : List (Input α)) (ws : List α)
    (h : PreservesAnchors f p) :
    parses p (ws.map f) = (parses p ws).map (List.map (List.map f)) := by
  induction p generalizing ws with
  | nil => cases ws <;> rfl
  | cons a p ih =>
    have ht : PreservesAnchors f p := fun l hl => h l (List.mem_cons_of_mem _ hl)
    cases a with
    | lit a =>
      cases ws with
      | nil => rfl
      | cons w ws =>
        simp only [List.map_cons, parses, h a (by simp) w]
        split
        · exact ih ws ht
        · rfl
    | span =>
      simp only [parses, List.length_map, List.map_bind]
      apply List.bind_congr
      intro k _
      rw [← List.map_drop, ih _ ht, List.map_map, List.map_map]
      simp [Function.comp_def, List.map_take]

/-- A plan with an unbound output slot cannot emit a clause. -/
def emit (env : Captures α) : List (Output α) → Option (List α)
  | [] => some []
  | .lit a :: q => (emit env q).map (a :: ·)
  | .copy i :: q => do
      let block ← env[i]?
      let tail ← emit env q
      return block ++ tail

def FixesInk (f : α → α) (q : List (Output α)) : Prop :=
  ∀ a, Output.lit a ∈ q → f a = a

theorem emit_map (f : α → α) (q : List (Output α)) (env : Captures α) (h : FixesInk f q) :
    emit (env.map (List.map f)) q = (emit env q).map (List.map f) := by
  induction q with
  | nil => rfl
  | cons a q ih =>
    have ht : FixesInk f q := fun l hl => h l (List.mem_cons_of_mem _ hl)
    cases a with
    | lit a =>
      have ha : f a = a := h a (by simp)
      simp only [emit, ih ht]
      cases emit env q <;> simp [ha]
    | copy i =>
      simp only [emit, List.getElem?_map, ih ht]
      cases env[i]? <;> cases emit env q <;> simp [List.map_append]

/-- The width test runs after unique recognition. Use constant true for the flexible arm,
or membership in this rule's observed width tuples for the fixed-width control. -/
def applyRule [DecidableEq α] (widthOK : List Nat → Bool) (p : List (Input α))
    (left right : List (Output α)) (ws : List α) : Option (List α × List α) :=
  match parses p ws with
  | [env] => if widthOK (env.map List.length) then do
                 let l ← emit env left
                 let r ← emit env right
                 return (l, r)
             else none
  | _ => none

/-- Replacing a capture by an arbitrary nonempty sequence leaves the output plan usable
whenever the assembled page still parses at most once and its new widths are admitted.
In the flexible arm the width premise is automatic. -/
theorem applyRule_of_unique_expansion [DecidableEq α] {p : List (Input α)}
    {env : Captures α} {ws : List α} (assembly : Expansion p env ws)
    (unique : (parses p ws).length ≤ 1) {widthOK : List Nat → Bool}
    (widths : widthOK (env.map List.length) = true) {left right : List (Output α)}
    {l r : List α} (hl : emit env left = some l) (hr : emit env right = some r) :
    applyRule widthOK p left right ws = some (l, r) := by
  have member := assembly.mem_parses
  obtain ⟨e, eq⟩ : ∃ e, parses p ws = [e] := by
    cases he : parses p ws with
    | nil => simp [he] at member
    | cons e tail =>
      cases tail with
      | nil => exact ⟨e, rfl⟩
      | cons => simp [he] at unique
  have same : env = e := by simpa [eq] using member
  subst e
  simp [applyRule, eq, widths, hl, hr]

/-- One fixed rule succeeds on the recoded page exactly when it succeeds on the original,
with both clause boundaries, the order of copies, and every repetition preserved. -/
theorem applyRule_map [DecidableEq α] (f : α → α) (widthOK : List Nat → Bool)
    (p : List (Input α)) (left right : List (Output α)) (ws : List α)
    (hp : PreservesAnchors f p) (hl : FixesInk f left) (hr : FixesInk f right) :
    applyRule widthOK p left right (ws.map f) =
      (applyRule widthOK p left right ws).map (fun (l, r) => (l.map f, r.map f)) := by
  simp only [applyRule, parses_map f p ws hp]
  cases parses p ws with
  | nil => rfl
  | cons env rest =>
    cases rest with
    | cons => rfl
    | nil =>
      have widths : (env.map (List.map f)).map List.length = env.map List.length := by
        simp [Function.comp_def]
      simp only [List.map_cons, List.map_nil, widths, emit_map f left env hl, emit_map f right env hr]
      cases widthOK (env.map List.length) <;> cases emit env left <;> cases emit env right <;> rfl

/-- Two nonadjacent spans and one literal anchor allow two segmentations when the anchor
occurs twice. Moving the right span ahead of the left and repeating it changes both clauses. -/
theorem ambiguous_anchor :
    let p : List (Input Nat) := [.span, .lit 0, .span]
    let page := [1, 0, 2, 0, 3]
    let left : List (Output Nat) := [.copy 1, .lit 7, .copy 0]
    let right : List (Output Nat) := [.copy 1]
    let e₁ := [[1], [2, 0, 3]]
    let e₂ := [[1, 0, 2], [3]]
    parses p page = [e₁, e₂] ∧
    emit e₁ left = some [2, 0, 3, 7, 1] ∧ emit e₁ right = some [2, 0, 3] ∧
    emit e₂ left = some [3, 7, 1, 0, 2] ∧ emit e₂ right = some [3] ∧
    applyRule (fun _ => true) p left right page = none ∧
    applyRule (· == [1, 3]) p left right page = none := by decide

/-- Unique recognition can admit a new width while two different clause plans both apply.
Only the first plan moves the right span to the front of the left clause. -/
theorem unique_capture_distinct_plans :
    let p : List (Input Nat) := [.span, .lit 0, .span]
    let ws := [1, 0, 2, 3]
    let moved : List (Output Nat) := [.copy 1, .lit 7, .copy 0]
    let kept : List (Output Nat) := [.copy 0, .lit 7, .copy 1]
    let right : List (Output Nat) := [.copy 1]
    parses p ws = [[[1], [2, 3]]] ∧
    applyRule (fun _ => true) p moved right ws = some ([2, 3, 7, 1], [2, 3]) ∧
    applyRule (· == [1, 1]) p moved right ws = none ∧
    applyRule (fun _ => true) p kept right ws = some ([1, 7, 2, 3], [2, 3]) := by decide

end IlmTheory.SpanGrammar
