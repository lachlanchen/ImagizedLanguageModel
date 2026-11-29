import Mathlib.Algebra.Order.Ring.Pow
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Linarith

/-!
# From one-step prediction to autonomous writing

A writer reads a history of observations (pictured words *and* the separator
that follows each), emits a word, and its own output is fed back through a
motor `fb : W → O`.

* `exact_self_fed_iff` : **feedback identity theorem**. If the motor renders
  each correct word exactly as the reference page shows it (including the
  separator), then the self-fed writer reproduces the first `k` reference words
  iff it is right at every step under the *reference* history. Exposure bias
  therefore cannot change exact-prefix scores: exact two- and three-word
  recovery is the conjunction of teacher-forced decisions.
* `separator_breaks_identity` : the hypothesis is not decorative. The present
  evaluator feeds back every emitted word with a blank separator
  (`scripts/evaluate_causal_book_words.py`, marks set to 0). A reader that is
  correct at every teacher-forced step can then fail when self-fed.
* `killed_chain_mass` and `reliability_bound` : for meaning-preserving (non-exact)
  continuations, if *every* acceptable history keeps the next step acceptable
  with probability at least `1 − ε` (an assumption about generated histories,
  testable by measuring ε on the model's own acceptable outputs), the whole
  `T`-step answer stays acceptable with probability at least `(1−ε)^T ≥ 1 − Tε`.
  Stopping is included by treating the stop decision as a word.
-/

open Finset

set_option linter.unusedSectionVars false

namespace IlmTheory

section Feedback

variable {W O : Type*}

/-- Words written by the self-fed writer after `k` steps from history `h`. -/
def selfRun (dec : List O → W) (fb : W → O) (h : List O) : ℕ → List W
  | 0 => []
  | k + 1 => selfRun dec fb h k ++ [dec (h ++ (selfRun dec fb h k).map fb)]

def refWords (ws : ℕ → W) (k : ℕ) : List W := (List.range k).map ws

def refObs (os : ℕ → O) (k : ℕ) : List O := (List.range k).map os

lemma selfRun_length (dec : List O → W) (fb : W → O) (h : List O) (k : ℕ) :
    (selfRun dec fb h k).length = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [selfRun, ih]

lemma refWords_length (ws : ℕ → W) (k : ℕ) : (refWords ws k).length = k := by
  simp [refWords]

lemma refWords_succ (ws : ℕ → W) (k : ℕ) : refWords ws (k + 1) = refWords ws k ++ [ws k] := by
  simp [refWords, List.range_succ]

lemma map_refWords (ws : ℕ → W) (os : ℕ → O) (fb : W → O) (k : ℕ)
    (hid : ∀ j < k, fb (ws j) = os j) : (refWords ws k).map fb = refObs os k := by
  unfold refWords refObs
  rw [List.map_map]
  apply List.map_congr_left
  intro j hj
  exact hid j (List.mem_range.mp hj)

/-- **Feedback identity theorem.** -/
theorem exact_self_fed_iff (dec : List O → W) (fb : W → O) (h : List O)
    (ws : ℕ → W) (os : ℕ → O) (k : ℕ) (hid : ∀ j < k, fb (ws j) = os j) :
    selfRun dec fb h k = refWords ws k ↔ ∀ j < k, dec (h ++ refObs os j) = ws j := by
  induction k with
  | zero => simp [selfRun, refWords]
  | succ k ih =>
    have hid' : ∀ j < k, fb (ws j) = os j := fun j hj => hid j (by omega)
    rw [refWords_succ]
    simp only [selfRun]
    constructor
    · intro heq
      obtain ⟨hpre, hlast⟩ := List.append_inj heq
        (by rw [selfRun_length, refWords_length])
      have hk := (ih hid').mp hpre
      intro j hj
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | hj
      · exact hk j hj
      · subst hj
        rw [hpre, map_refWords ws os fb j hid'] at hlast
        simpa using hlast
    · intro hall
      have hpre := (ih hid').mpr (fun j hj => hall j (by omega))
      rw [hpre, map_refWords ws os fb k hid', hall k (by omega)]

end Feedback

/-- **The separator matters.** Reference: two copies of the word `true`, each
followed by a comma. The motor writes words with a blank. This reader uses the
punctuation it sees; it is right at both teacher-forced steps yet wrong when
self-fed. -/
theorem separator_breaks_identity :
    let dec : List (Bool × Bool) → Bool := fun hist =>
      match hist.getLast? with
      | none => true
      | some (_, comma) => comma
    let fb : Bool → Bool × Bool := fun w => (w, false)
    let ws : ℕ → Bool := fun _ => true
    let os : ℕ → Bool × Bool := fun _ => (true, true)
    (∀ j < 2, dec ([] ++ refObs os j) = ws j) ∧ selfRun dec fb [] 2 ≠ refWords ws 2 := by
  intro dec fb ws os
  constructor
  · intro j hj
    interval_cases j <;> rfl
  · decide

section Reliability

/-- Probability of staying inside a good set `G` for `T` steps of a finite
Markov chain on histories (mass is killed when it leaves `G`). -/
def killed {S : Type*} [Fintype S] [DecidableEq S] (K : S → S → ℝ) (G : Finset S)
    (μ₀ : S → ℝ) : ℕ → S → ℝ
  | 0 => fun s => if s ∈ G then μ₀ s else 0
  | t + 1 => fun s' => if s' ∈ G then ∑ s in G, killed K G μ₀ t s * K s s' else 0

variable {S : Type*} [Fintype S] [DecidableEq S]

lemma killed_nonneg (K : S → S → ℝ) (G : Finset S) (μ₀ : S → ℝ)
    (hK : ∀ s s', 0 ≤ K s s') (hμ : ∀ s, 0 ≤ μ₀ s) (t : ℕ) (s : S) : 0 ≤ killed K G μ₀ t s := by
  induction t generalizing s with
  | zero => simp only [killed]; split_ifs <;> simp [hμ]
  | succ t ih =>
    simp only [killed]; split_ifs
    · exact Finset.sum_nonneg fun x _ => mul_nonneg (ih x) (hK x s)
    · exact le_refl 0

/-- One step loses at most a fraction `ε` of the surviving mass. -/
theorem killed_chain_mass (K : S → S → ℝ) (G : Finset S) (μ₀ : S → ℝ) (ε : ℝ)
    (hK : ∀ s s', 0 ≤ K s s') (hμ : ∀ s, 0 ≤ μ₀ s)
    (hgood : ∀ s ∈ G, 1 - ε ≤ ∑ s' in G, K s s') (t : ℕ) :
    (1 - ε) * ∑ s in G, killed K G μ₀ t s ≤ ∑ s' in G, killed K G μ₀ (t + 1) s' := by
  have hstep : ∑ s' in G, killed K G μ₀ (t + 1) s' =
      ∑ s in G, killed K G μ₀ t s * ∑ s' in G, K s s' := by
    simp only [killed]
    rw [Finset.sum_congr rfl fun s' hs' => if_pos hs', Finset.sum_comm]
    exact Finset.sum_congr rfl fun s _ => by rw [Finset.mul_sum]
  rw [hstep, Finset.mul_sum]
  refine Finset.sum_le_sum fun s hs => ?_
  have := killed_nonneg K G μ₀ hK hμ t s
  nlinarith [hgood s hs]

/-- **Reliability under self-generated histories.** -/
theorem reliability_bound (a : ℕ → ℝ) (ε : ℝ) (h0 : a 0 = 1) (hε1 : ε ≤ 1)
    (hstep : ∀ t, (1 - ε) * a t ≤ a (t + 1)) (T : ℕ) :
    1 - T * ε ≤ (1 - ε) ^ T ∧ (1 - ε) ^ T ≤ a T := by
  constructor
  · have := one_add_mul_le_pow (a := -ε) (by linarith) T
    simpa [sub_eq_add_neg, mul_neg] using this
  · induction T with
    | zero => simp [h0]
    | succ T ih =>
      calc (1 - ε) ^ (T + 1) = (1 - ε) * (1 - ε) ^ T := pow_succ' _ _
        _ ≤ (1 - ε) * a T := mul_le_mul_of_nonneg_left ih (by linarith)
        _ ≤ a (T + 1) := hstep T

end Reliability

end IlmTheory
