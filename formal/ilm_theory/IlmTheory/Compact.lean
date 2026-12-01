import Mathlib

/-!
# One cell for an unbranched tail

A view of the mixer (`ilm/mixer.py`) keeps, for a context and for every yes/no question on the
paths of the signs that have followed it, how often each answer was given. A context that has been
followed by one sign only costs a cell for every question on that sign's path, and at the scale of
a large text most contexts are of this kind. With `compact=True` one cell keeps the follower and
its count in place of all the cells below, and the path is opened into cells when a second follower
comes.

Proved here, for any code of the signs (`path` gives each sign its answers):

* counting is additive in what has been met (`answers_cons`);
* if every follower met below a question `q` is the same sign `f`, then the count of any answer at
  any question below `q` is the number of times `f` was met if the answer lies on `f`'s path, and
  zero otherwise (`one_cell_stands_for_the_tail`): the cell `(f, count)` holds everything the
  cells below would;
* in particular nothing stands off the path (`nothing_off_the_path`);
* when a further sign `g` comes, every count below is what the cell says plus one where `g`'s path
  goes (`opening_the_path`), which is what the library writes when it opens the path.
-/

namespace IlmTheory.Compact

variable {σ : Type} [DecidableEq σ]

/-- How often, among the signs `met` after a context, the question reached by the answers `q` was
answered `b`: the number of them whose path begins with `q` and then `b`. -/
def answers (path : σ → List Bool) (met : List σ) (q : List Bool) (b : Bool) : ℕ :=
  met.countP fun s => decide ((q ++ [b]) <+: path s)

omit [DecidableEq σ] in
/-- Counting is additive: one more sign adds one where its path goes. -/
theorem answers_cons (path : σ → List Bool) (met : List σ) (g : σ) (q : List Bool) (b : Bool) :
    answers path (g :: met) q b = answers path met q b + if (q ++ [b]) <+: path g then 1 else 0 := by
  unfold answers
  rw [List.countP_cons]
  simp

/-- If every sign met below the question `q` is the same sign `f`, the count of an answer `b` at any
question `q'` below `q` is the number of times `f` was met when `b` lies on `f`'s path there, and
zero otherwise. One cell holding `f` and that number stands for all the cells below `q`. -/
theorem one_cell_stands_for_the_tail (path : σ → List Bool) (met : List σ) (q : List Bool) (f : σ)
    (h : ∀ s ∈ met, q <+: path s → s = f) (q' : List Bool) (b : Bool) (hq : q <+: q') :
    answers path met q' b = if (q' ++ [b]) <+: path f then met.count f else 0 := by
  have below : ∀ s, (q' ++ [b]) <+: path s → q <+: path s := fun s hs =>
    (hq.trans (List.prefix_append q' [b])).trans hs
  unfold answers
  split_ifs with hf
  · rw [List.count, List.countP_congr]
    intro s hs
    constructor
    · intro hp
      have : s = f := h s hs (below s (of_decide_eq_true hp))
      simp [this]
    · intro hp
      have : s = f := by simpa using hp
      simpa [this] using hf
  · rw [List.countP_eq_zero]
    intro s hs hp
    have hp' := of_decide_eq_true hp
    have : s = f := h s hs (below s hp')
    exact hf (this ▸ hp')

/-- Below `q`, off the path of the one sign met, nothing has been counted. -/
theorem nothing_off_the_path (path : σ → List Bool) (met : List σ) (q : List Bool) (f : σ)
    (h : ∀ s ∈ met, q <+: path s → s = f) (q' : List Bool) (b : Bool) (hq : q <+: q')
    (off : ¬ (q' ++ [b]) <+: path f) : answers path met q' b = 0 := by
  rw [one_cell_stands_for_the_tail path met q f h q' b hq, if_neg off]

/-- When a further sign `g` comes, every count below `q` is what the one cell says, plus one where
`g`'s path goes: what the library writes when it opens the path into cells. -/
theorem opening_the_path (path : σ → List Bool) (met : List σ) (q : List Bool) (f g : σ)
    (h : ∀ s ∈ met, q <+: path s → s = f) (q' : List Bool) (b : Bool) (hq : q <+: q') :
    answers path (g :: met) q' b
      = (if (q' ++ [b]) <+: path f then met.count f else 0) + if (q' ++ [b]) <+: path g then 1 else 0 := by
  rw [answers_cons, one_cell_stands_for_the_tail path met q f h q' b hq]

end IlmTheory.Compact
