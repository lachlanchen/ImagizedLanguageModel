import IlmTheory.SideInformation
import Mathlib.Data.List.Count
import Mathlib.Data.List.Perm
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.Convex.SpecificFunctions.Basic

/-!
# Learning by counting, with no gradient step (E14)

A count memory is a function of the corpus that needs one pass, can be merged
across shards and eras, and does not depend on the order of the data. A mixture
of exact distributions (counts, a page cache, exact-match induction) is again an
exact distribution, never loses more than `log (1 / w)` to any component, and
its weights are fitted by a concave problem.

* `count_merge` : the events counted in two corpora add. Building a memory in
  shards and merging gives the same counts; adding the corpus of another era
  costs only that corpus and leaves the earlier counts untouched.
* `count_order_free` : permuting the books of a corpus changes no count. There
  is no curriculum and no forgetting.
* `mixture_normalised` : a convex mixture of distributions is a distribution.
* `mixture_regret` : `-log (∑ w q) ≤ -log w i - log q i` for every component.
* `mixture_loglik_concave` : the log-likelihood of mixture weights is concave,
  so the weight fit has no spurious optimum.
* `chunk_steps_lower`, `chunk_steps_full` : a reader whose step carries at most
  `C` bits needs at least `H / C` steps for a text of `H` bits, with equality
  when every step is full. Equal-information visual units are optimal.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

section Counting

variable {α β : Type*} [DecidableEq β]

/-- Occurrences of the event `x` in a corpus of books, where `events` lists the
counted events of one book (for example its n-grams, with their boundaries). -/
def corpusCount (events : List α → List β) (books : List (List α)) (x : β) : ℕ :=
  (books.map fun b => (events b).count x).sum

/-- **Counts merge.** -/
theorem count_merge (events : List α → List β) (b₁ b₂ : List (List α)) (x : β) :
    corpusCount events (b₁ ++ b₂) x = corpusCount events b₁ x + corpusCount events b₂ x := by
  simp [corpusCount, List.map_append, List.sum_append]

/-- **Counts do not depend on the order of the books.** -/
theorem count_order_free (events : List α → List β) (b₁ b₂ : List (List α)) (h : b₁.Perm b₂)
    (x : β) : corpusCount events b₁ x = corpusCount events b₂ x := by
  unfold corpusCount
  exact (h.map _).sum_eq

/-- Adding a new corpus never lowers an earlier count: nothing is forgotten. -/
theorem count_monotone (events : List α → List β) (b₁ b₂ : List (List α)) (x : β) :
    corpusCount events b₁ x ≤ corpusCount events (b₁ ++ b₂) x := by
  rw [count_merge]; exact Nat.le_add_right _ _

end Counting

section Mixture

variable {ι : Type*} [Fintype ι]

/-- A convex mixture of distributions is a distribution. -/
theorem mixture_normalised {Y : Type*} [Fintype Y] (w : ι → ℝ) (q : ι → Y → ℝ)
    (hw : ∑ j, w j = 1) (hq : ∀ j, ∑ y, q j y = 1) : ∑ y, ∑ j, w j * q j y = 1 := by
  rw [Finset.sum_comm]
  simp only [← Finset.mul_sum, hq, mul_one, hw]

/-- **A mixture loses at most `log (1 / w i)` to its component `i`.** -/
theorem mixture_regret (w q : ι → ℝ) (hw : ∀ j, 0 ≤ w j) (hq : ∀ j, 0 ≤ q j) (i : ι)
    (hwi : 0 < w i) (hqi : 0 < q i) :
    -Real.log (∑ j, w j * q j) ≤ -Real.log (w i) - Real.log (q i) := by
  have hle : w i * q i ≤ ∑ j, w j * q j :=
    Finset.single_le_sum (f := fun j => w j * q j) (fun j _ => mul_nonneg (hw j) (hq j))
      (Finset.mem_univ i)
  have h := Real.log_le_log (mul_pos hwi hqi) hle
  rw [Real.log_mul hwi.ne' hqi.ne'] at h
  linarith

/-- **The weight fit is concave.** For component likelihoods `a` at one position,
the log-likelihood of the weights is concave along every segment. -/
theorem mixture_loglik_concave (a w w' : ι → ℝ) (t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hx : 0 < ∑ j, w j * a j) (hy : 0 < ∑ j, w' j * a j) :
    (1 - t) * Real.log (∑ j, w j * a j) + t * Real.log (∑ j, w' j * a j)
      ≤ Real.log (∑ j, ((1 - t) * w j + t * w' j) * a j) := by
  have hc := strictConcaveOn_log_Ioi.concaveOn
  have h := hc.2 (Set.mem_Ioi.2 hx) (Set.mem_Ioi.2 hy) (sub_nonneg.2 ht1) ht0 (by ring)
  simp only [smul_eq_mul] at h
  have e : ∑ j, ((1 - t) * w j + t * w' j) * a j =
      (1 - t) * ∑ j, w j * a j + t * ∑ j, w' j * a j := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [e]
  exact h

end Mixture

section Reading

/-- **A reader with capacity `C` per step needs at least `H / C` steps.** -/
theorem chunk_steps_lower {m : ℕ} (h : Fin m → ℝ) (C H : ℝ) (hC : 0 < C)
    (hcap : ∀ i, h i ≤ C) (hsum : ∑ i, h i = H) : H / C ≤ m := by
  rw [div_le_iff₀ hC]
  calc H = ∑ i, h i := hsum.symm
    _ ≤ ∑ _i : Fin m, C := Finset.sum_le_sum fun i _ => hcap i
    _ = m * C := by simp

/-- The bound is met exactly when every step is full. -/
theorem chunk_steps_full {m : ℕ} (h : Fin m → ℝ) (C H : ℝ) (hC : 0 < C)
    (hfull : ∀ i, h i = C) (hsum : ∑ i, h i = H) : H / C = m := by
  have : H = m * C := by rw [← hsum]; simp [hfull]
  rw [this, mul_div_assoc, div_self hC.ne', mul_one]

end Reading

end IlmTheory
