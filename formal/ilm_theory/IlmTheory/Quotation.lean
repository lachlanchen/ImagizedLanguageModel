import Init

/-!
# What changing an address can repair

The state contains the input page, feedback history and remaining capacity.
The common gate may write a symbol, issue a control, request a source
interval, or halt. Include every nonterminal noncopy command in A. Only
the interval function is allowed to change. A scheduler must expose the
first copy request even if it later truncates a long reply.

For a unique uncoded mark requiring an unaccompanied one-cell lift and
then HALT, an admissible address must clear both gates. This statement is
about a fixed input, including earlier answers if they re-enter the page.
-/

namespace IlmTheory.Quotation

inductive Gate (A : Type) where
  | other : A → Gate A
  | copy
  | halt
  deriving DecidableEq

inductive Action (A I : Type) where
  | other : A → Action A I
  | copy : I → Action A I
  | halt
  deriving DecidableEq

variable {S A I : Type}

structure Writer (S A I : Type) where
  gate : S → Gate A
  follow : S → Action A I → S

variable (w : Writer S A I)

def run (address : S → I) : Nat → S → List (Action A I)
  | 0, _ => []
  | n+1, s =>
    match w.gate s with
    | .halt => [.halt]
    | .other a => .other a :: run address n (w.follow s (.other a))
    | .copy => .copy (address s) :: run address n (w.follow s (.copy (address s)))

/-- The observable actions through the first copy request, hiding its address. -/
def common : List (Action A I) → List (Gate A)
  | [] => []
  | .halt :: _ => [.halt]
  | .copy _ :: _ => [.copy]
  | .other a :: t => .other a :: common t

def unaddressed : List (Action A I) → Prop
  | [] => True
  | .halt :: t => unaddressed t
  | .copy _ :: _ => False
  | .other _ :: t => unaddressed t

theorem same_prefix (p q : S → I) (n : Nat) (s : S) :
    common (run w p n s) = common (run w q n s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    cases hg : w.gate s <;> simp [run, hg, common, ih]

theorem same_unaddressed (p q : S → I) (n : Nat) (s : S)
    (h : unaddressed (run w p n s)) : run w p n s = run w q n s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    cases hg : w.gate s with
    | halt => simp [run, hg]
    | copy => simp [run, hg, unaddressed] at h
    | other a =>
      simp [run, hg, unaddressed] at h
      simp [run, hg, ih _ h]

theorem ends_next (p : S → I) (n : Nat) (s : S) :
    run w p (n+1) s = [.halt] ↔ w.gate s = .halt := by
  cases hg : w.gate s <;> simp [run, hg]

/-- An interval may be correct in isolation yet fail the next gate. -/
def feasible (s : S) (i : I) : Prop :=
  w.gate s = .copy ∧ w.gate (w.follow s (.copy i)) = .halt

theorem exact_iff (p : S → I) (n : Nat) (s : S) (i : I) :
    run w p (n+2) s = [.copy i, .halt] ↔ p s = i ∧ feasible w s i := by
  refine ⟨?_, ?_⟩
  · cases hg : w.gate s with
    | halt => simp [run, hg]
    | other a => simp [run, hg]
    | copy =>
      rw [run, hg]
      simp only [List.cons.injEq, Action.copy.injEq]
      rintro ⟨rfl, he⟩
      exact ⟨rfl, hg, (ends_next w p n _).mp he⟩
  · rintro ⟨rfl, h, he⟩
    rw [run, h]
    exact congrArg (List.cons _) ((ends_next w p n _).mpr he)

theorem feasible_iff (n : Nat) (s : S) (i : I) :
    feasible w s i ↔ ∃ p : S → I, run w p (n+2) s = [.copy i, .halt] := by
  constructor
  · intro h
    exact ⟨fun _ => i, (exact_iff w _ _ _ _).mpr ⟨rfl, h⟩⟩
  · rintro ⟨p, hp⟩
    exact ((exact_iff w _ _ _ _).mp hp).2

/-- Physical aliases need not have unique addresses. -/
theorem any_alias (p : S → I) (n : Nat) (s : S) (accepted : I → Prop) :
    (∃ i, accepted i ∧ run w p (n+2) s = [.copy i, .halt]) ↔
      accepted (p s) ∧ feasible w s (p s) := by
  constructor
  · rintro ⟨i, ok, h⟩
    rcases (exact_iff w _ _ _ _).mp h with ⟨rfl, stops⟩
    exact ⟨ok, stops⟩
  · rintro ⟨ok, stops⟩
    exact ⟨p s, ok, (exact_iff w _ _ _ _).mpr ⟨rfl, stops⟩⟩

theorem conflicting_targets (p : S → I) (m n : Nat) (s : S) (i j : I)
    (h : i ≠ j) (hi : run w p (m+2) s = [.copy i, .halt]) :
    run w p (n+2) s ≠ [.copy j, .halt] := by
  intro hj
  exact h (((exact_iff w _ _ _ _).mp hi).1.symm.trans ((exact_iff w _ _ _ _).mp hj).1)

end IlmTheory.Quotation
