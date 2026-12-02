import Mathlib

namespace GroundedInk
open scoped BigOperators

variable {State Word Route : Type*} [Fintype Route]

/-- A route weight already includes compatibility with the observed word.
A spelling route's weight includes its end-of-word decision. -/
def paths (p : State → Word → Route → ℝ) (transition : State → Word → Route → State)
    (finish : State → ℝ) (s : State) : List Word → ℝ
  | [] => finish s
  | w :: ws => ∑ a, p s w a * paths p transition finish (transition s w a) ws

/-- Conditional surface likelihood, evaluated once per emitted word. -/
def surface (p : State → Word → Route → ℝ) (step : State → Word → State)
    (finish : State → ℝ) (s : State) : List Word → ℝ
  | [] => finish s
  | w :: ws => (∑ a, p s w a) * surface p step finish (step s w) ws

/-- Zero-weight paths can have arbitrary successors. On every nonzero route,
feeding back only the written word makes the product of surface terms exact.
The terminal stop is included. No independence between successive words is assumed. -/
theorem collapse_paths (p : State → Word → Route → ℝ)
    (transition : State → Word → Route → State) (step : State → Word → State)
    (finish : State → ℝ)
    (same : ∀ s w a, p s w a ≠ 0 → transition s w a = step s w)
    (s : State) (ws : List Word) :
    paths p transition finish s ws = surface p step finish s ws := by
  induction ws generalizing s with
  | nil => rfl
  | cons w ws ih =>
    simp only [paths, surface, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro a _
    by_cases h : p s w a = 0
    · simp [h]
    · rw [same s w a h, ih]

/-- If an address is remembered behind an identical visible word, a fixed
surface successor can give the wrong probability of stopping. The two equally
likely routes here emit the same observed word and disagree on whether to stop. -/
theorem route_memory_matters :
    paths (fun (_ : Bool) (_ : Unit) (_ : Bool) => (1/2 : ℝ))
        (fun _ _ a => a) (fun s => if s then 1 else 0) false [()] ≠
    surface (fun (_ : Bool) (_ : Unit) (_ : Bool) => (1/2 : ℝ))
        (fun _ _ => false) (fun s => if s then 1 else 0) false [()] := by
  norm_num [paths, surface, Fintype.sum_bool]

#print axioms collapse_paths
#print axioms route_memory_matters
end GroundedInk
