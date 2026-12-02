import Std

namespace CausalBookSupervision

/-- A state after reading a prefix is independent of every possible continuation.
A transition consumes a pictured word and its already observed following separator. -/
def prefixState (step : σ → α → σ) (init : σ) (n : Nat) (xs : List α) : σ :=
  (xs.take n).foldl step init

theorem noFuture (step : σ → α → σ) (init : σ) (past a b : List α) :
    prefixState step init past.length (past ++ a) =
    prefixState step init past.length (past ++ b) := by
  simp [prefixState]

/-- An attention block is causal if equal observed prefixes give equal output
prefixes for all suffixes. Such blocks, their readouts and pointwise motor
layers may be composed without exposing a future target. -/
def Causal (f : List α → List β) : Prop :=
  ∀ n x y, x.take n = y.take n → (f x).take n = (f y).take n

theorem causalComposition (f : List α → List β) (g : List β → List γ)
    (hf : Causal f) (hg : Causal g) : Causal (g ∘ f) := by
  intro n x y h
  exact hg n (f x) (f y) (hf n x y h)

theorem stackCausal (layers : List (List α → List α))
    (h : ∀ f ∈ layers, Causal f) : Causal (fun xs => layers.foldl (fun a f => f a) xs) := by
  induction layers with
  | nil => intro n x y p; exact p
  | cons f fs ih =>
    have hf := h f (List.mem_cons_self ..)
    have hs := ih (fun g hg => h g (List.mem_cons_of_mem f hg))
    intro n x y p
    exact hs n (f x) (f y) (hf n x y p)

/-- An exposure is a (window, position) pair. One interval per pass covers all
eligible positions exactly once even when a book-window length is not divisible by four. -/
def quarter (n k : Nat) := (n*k)/4

theorem quartersTelescope (n : Nat) :
    (quarter n 1 - quarter n 0) + (quarter n 2 - quarter n 1) +
    (quarter n 3 - quarter n 2) + (quarter n 4 - quarter n 3) = n := by
  simp [quarter]
  omega

/-- For two labelled options in a mirrored pair, the same option-independent
context correction can be subtracted from each matched option across both
premises without changing the signed interaction. It cannot manufacture a
positive interaction for a reader that ignores the premise. -/
theorem mirrorInteraction (p₁ p₂ m₁ m₂ n₁ n₂ : Int) :
    ((p₁-n₁)-(p₂-n₂)) + ((m₂-n₂)-(m₁-n₁)) =
    (p₁-p₂) + (m₂-m₁) := by omega

theorem bothCorrectRequiresInteraction (p₁ p₂ m₁ m₂ : Int)
    (one : p₁ > p₂) (two : m₂ > m₁) : (p₁-p₂)+(m₂-m₁) > 0 := by omega

end CausalBookSupervision
