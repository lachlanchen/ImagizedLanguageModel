import Init

/-!
# Checked blocks of tentative visual decisions

An observation may include a stop with its final action, or a width
overflow with no ink. A next state of none always ends the response.
The transition may carry the entire page, prefix and remaining width.
The speculative transition may continue arbitrarily after any
unresolved step or stop. A single inspected miss discards the tail.

The assumptions concern *decisions and visible state*. They do not say
that changing a floating point kernel leaves those quantities equal.
-/

namespace IlmTheory.VisualReplay

variable {S A : Type}

abbrev Move (S A : Type) := A × Option S

def ordinary (f : S → Move S A) : Nat → S → List A
  | 0, _ => []
  | n + 1, s =>
    let (a, next) := f s
    a :: match next with
    | none => []
    | some t => ordinary f n t

/-- Run the tentative kernel, without inspecting any intermediate decision. -/
def propose (d : S → Option (Move S A)) (g : S → S) :
    Nat → S → List (Option (Move S A))
  | 0, _ => []
  | n + 1, s => d s :: propose d g n (g s)

/-- If the current block is empty, produce one step and up to extra more. -/
def openBlock (d : S → Option (Move S A)) (g : S → S) (extra n : Nat)
    (s : S) : List (Option (Move S A)) →
    Option (Move S A) × List (Option (Move S A))
  | [] => (d s, propose d g (min extra n) (g s))
  | a :: rest => (a, rest)

/-- At the first missing certificate, solve the current problem fully.
The state before that decision is the last trusted state. -/
def inspect (f : S → Move S A) (d : S → Option (Move S A)) (g : S → S)
    (extra : Nat) : Nat → S → List (Option (Move S A)) → List A
  | 0, _, _ => []
  | n + 1, s, pending =>
    let (p, rest) := openBlock d g extra n s pending
    let (a, next) := p.getD (f s)
    a :: match next with
    | none => []
    | some t => inspect f d g extra n t (if p.isSome then rest else [])

def Sound (f : S → Move S A) (d : S → Option (Move S A)) (g : S → S) : Prop :=
  ∀ s m, d s = some m →
    m = f s ∧ (∀ t, m.2 = some t → g s = t)

theorem open_proposal (d : S → Option (Move S A)) (g : S → S)
    (extra n k : Nat) (s : S) :
    openBlock d g extra n s (propose d g k s) =
      (d s, propose d g (if k = 0 then min extra n else k - 1) (g s)) := by
  cases k <;> simp [propose, openBlock]

theorem verified_suffix (f : S → Move S A) (d : S → Option (Move S A))
    (g : S → S) (ok : Sound f d g) (extra n : Nat) (s : S) (k : Nat) :
    inspect f d g extra n s (propose d g k s) = ordinary f n s := by
  induction n generalizing s k with
  | zero => rfl
  | succ n ih =>
    rw [inspect, ordinary, open_proposal]
    cases h : d s with
    | none =>
      cases hf : f s with
      | mk a next =>
        cases next with
        | none => rfl
        | some t => exact congrArg (List.cons a) (ih t 0)
    | some m =>
      have valid := ok s m h
      rw [← valid.1]
      cases m with
      | mk a next =>
        cases next with
        | none => rfl
        | some t =>
          have move : g s = t := valid.2 t rfl
          rw [move]
          exact congrArg (List.cons a) (ih t _)

/-- Four tentative steps, any remaining budget, any initial visible prefix. -/
theorem four_at_once (f : S → Move S A) (d : S → Option (Move S A))
    (g : S → S) (ok : Sound f d g) (n : Nat) (s : S) :
    inspect f d g 3 n s [] = ordinary f n s :=
  verified_suffix f d g ok 3 n s 0

/-- Changes to inactive cache storage are unobservable if the visible
state determines the decision and determines the next visible state. -/
theorem cache_projection {V : Type} (view : S → V)
    (f : S → Move S A) (visible : V → Move V A)
    (step : ∀ s, visible (view s) = ((f s).1, (f s).2.map view))
    (n : Nat) (s : S) :
    ordinary f n s = ordinary visible n (view s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    rw [ordinary, ordinary, step]
    cases h : f s with
    | mk a next =>
      cases next with
      | none => rfl
      | some t => exact congrArg (List.cons a) (ih t)

theorem full_replay {V : Type} (view : S → V)
    (f : S → Move S A) (d : S → Option (Move S A)) (g : S → S)
    (visible : V → Move V A)
    (step : ∀ s, visible (view s) = ((f s).1, (f s).2.map view))
    (ok : Sound f d g) (n : Nat) (s : S) :
    inspect f d g 3 n s [] = ordinary visible n (view s) :=
  (four_at_once f d g ok n s).trans (cache_projection view f visible step n s)


/-- Accounting of tentative transitions, excluding the complete solvers.
Each nonfinal inspection accepts four steps or ends with a repair. The
last inspection may also terminate on a budget, width or stop. -/
inductive Blocks : Nat → Nat → Nat → Nat → Prop
  | empty : Blocks 0 0 0 0
  | last (a b r : Nat) (lo : 1 ≤ a) (seen : a ≤ b) (hi : b ≤ 4) (one : r ≤ 1) :
      Blocks a 1 b r
  | full {n c t r} : Blocks n c t r → Blocks (n+4) (c+1) (t+4) r
  | repair {n c t r} (a b : Nat) (lo : 1 ≤ a) (seen : a ≤ b) (hi : b ≤ 4) :
      Blocks n c t r → Blocks (n+a) (c+1) (t+b) (r+1)

theorem block_work {n c t r : Nat} (log : Blocks n c t r) :
    r ≤ c ∧ c ≤ n ∧ n ≤ t ∧ t ≤ 4*c ∧ 4*c ≤ n + 3*(r+1) := by
  induction log <;> omega

theorem waste {n c t r : Nat} (log : Blocks n c t r) :
    t - n ≤ 3*r + 3 := by
  have bound := block_work log
  omega

theorem no_repairs {n c t : Nat} (log : Blocks n c t 0) :
    c = (n + 3) / 4 := by
  have bound := block_work log
  omega

/-- A concrete failure if a provisional mark is accepted without proof. -/
theorem missing_certificate :
    ∃ (f : Bool → Move Bool Bool) (d : Bool → Option (Move Bool Bool)) (g : Bool → Bool),
      inspect f d g 3 2 false [] ≠ ordinary f 2 false := by
  exact ⟨fun s => (s, none), fun _ => some (true, none), id, by decide⟩

end IlmTheory.VisualReplay
