import Mathlib
import IlmTheory.Alike

/-!
# Codes that know nothing of the signs

`IlmTheory.Alike` says what a count holds when its cell is addressed by a coarse code of the context:
every context's count weighted by its likeness to the context being read. A control of the measurement
replaces the codes by partitions of the signs drawn at random, which know nothing of the signs. Two
different contexts then share a cell with one and the same chance `q` (for a partition into `B` classes
drawn uniformly, `q = 1/B`), whatever the contexts are. This file says what such a blind code gives.

`flat q` is that likeness: one for a context and itself, `q` for every other.

* `sum_flat`, `evidence_flat`, `estimate_flat`: a context met `n` times beside others met `R` times in
  all finds `n + q R` answers in its cell, and reads the rate
  `(n p + q (S − n p)) / (n + q R)`, where `S` is the yes-count of all.
* `estimate_flat_shrinks`: that is `keep · (its own rate) + (1 − keep) · (the rate of the rest)` with
  `keep q n R = n / (n + q R)`: the count's own rate shrunk toward the rate of the other contexts.
* `keep_mono_count`, `keep_anti_blur`, `keep_mem_Icc`, `keep_eq_half_iff`: the share a context keeps of
  its own rate rises with its count and falls with the blur; it is one half exactly when its count
  equals `q` times the count of the rest. Contexts met often are kept, contexts met seldom are merged.
* `estimate_flat_error`, `estimate_flat_error_le`: the error against the context's own rate is
  `(1 − keep)` times the distance to the rate of the rest, never more than that distance.
* `estimate_flat_exact`, `estimate_flat_dropped`: with `q = 0` the sign is kept and the context reads
  its own rate; with `q = 1` the sign is dropped and every context reads the rate of all.
* `estimate_flat_unmet`: a context never met reads exactly the rate of the rest, whatever `q` is. A
  blind code tells a new context nothing that the shorter context does not tell; only a code under
  which like contexts share more than unlike ones can (`IlmTheory.Alike.estimate_error_le_of_alike`).
* `estimate_flat_between`: the reading lies between the context's own rate and the rate of the rest.
-/

namespace IlmTheory.Blind

open Finset IlmTheory.Alike

variable {X : Type*} [Fintype X] [DecidableEq X]

/-- A likeness that knows nothing of the contexts: one for a context and itself, `q` for every other. -/
def flat (q : ℝ) (x y : X) : ℝ := if y = x then 1 else q

theorem sum_flat (q : ℝ) (a : X → ℝ) (x : X) :
    ∑ y, flat q x y * a y = a x + q * (∑ y, a y - a x) := by
  have h : ∀ y, flat q x y * a y = q * a y + (if y = x then (1 - q) * a y else 0) := by
    intro y
    unfold flat
    split_ifs <;> ring
  simp_rw [h]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_ite_eq' Finset.univ x]
  simp only [Finset.mem_univ, if_true]
  ring

/-- A context met `n` times beside others met `R` times in all finds `n + q R` answers in its cell. -/
theorem evidence_flat (q : ℝ) (m : X → ℝ) (x : X) :
    evidence (flat q) m x = m x + q * (∑ y, m y - m x) := by
  unfold evidence
  exact sum_flat q m x

theorem estimate_flat (q : ℝ) (m p : X → ℝ) (x : X) :
    estimate (flat q) m p x
      = (m x * p x + q * (∑ y, m y * p y - m x * p x)) / (m x + q * (∑ y, m y - m x)) := by
  unfold estimate
  rw [evidence_flat]
  congr 1
  have h := sum_flat q (fun y => m y * p y) x
  simp only [← mul_assoc] at h
  exact h

/-- The share of its own rate that a context met `n` times keeps, beside others met `R` times in all,
under a blind code of blur `q`. -/
noncomputable def keep (q n R : ℝ) : ℝ := n / (n + q * R)

/-- The rate of the other contexts together. -/
noncomputable def restRate (m p : X → ℝ) (x : X) : ℝ :=
  (∑ y, m y * p y - m x * p x) / (∑ y, m y - m x)

/-- Under a blind code a context reads its own rate shrunk toward the rate of the rest. -/
theorem estimate_flat_shrinks (q : ℝ) (m p : X → ℝ) (x : X) (hq : 0 ≤ q) (hm : 0 < m x)
    (hR : 0 < ∑ y, m y - m x) :
    estimate (flat q) m p x
      = keep q (m x) (∑ y, m y - m x) * p x
        + (1 - keep q (m x) (∑ y, m y - m x)) * restRate m p x := by
  rw [estimate_flat]
  unfold keep restRate
  field_simp
  ring

theorem keep_mem_Icc (q n R : ℝ) (hq : 0 ≤ q) (hn : 0 < n) (hR : 0 ≤ R) :
    0 ≤ keep q n R ∧ keep q n R ≤ 1 := by
  unfold keep
  have hd : 0 < n + q * R := by positivity
  constructor
  · positivity
  · rw [div_le_one hd]
    nlinarith [mul_nonneg hq hR]

/-- The more often a context was met, the more of its own rate it keeps. -/
theorem keep_mono_count (q R : ℝ) (hq : 0 ≤ q) (hR : 0 ≤ R) {n n' : ℝ} (hn : 0 < n) (h : n ≤ n') :
    keep q n R ≤ keep q n' R := by
  unfold keep
  have hc : 0 ≤ q * R := mul_nonneg hq hR
  have hd : 0 < n + q * R := by positivity
  have hd' : 0 < n' + q * R := by linarith
  rw [div_le_div_iff hd hd']
  nlinarith [mul_le_mul_of_nonneg_right h hc]

/-- The coarser the code, the less of its own rate a context keeps. -/
theorem keep_anti_blur (n R : ℝ) (hn : 0 < n) (hR : 0 ≤ R) {q q' : ℝ} (hq : 0 ≤ q) (h : q ≤ q') :
    keep q' n R ≤ keep q n R := by
  unfold keep
  have hd : 0 < n + q * R := by positivity
  have hd' : 0 < n + q' * R := by nlinarith [mul_le_mul_of_nonneg_right h hR, mul_nonneg hq hR]
  rw [div_le_div_iff hd' hd]
  nlinarith [mul_le_mul_of_nonneg_right h hR, mul_nonneg hn.le (mul_nonneg (sub_nonneg.mpr h) hR)]

/-- A context keeps half of its own rate exactly when its count equals the blur times the count of the
rest. -/
theorem keep_eq_half_iff (q n R : ℝ) (hq : 0 ≤ q) (hn : 0 < n) (hR : 0 ≤ R) :
    keep q n R = 1 / 2 ↔ n = q * R := by
  unfold keep
  have hd : 0 < n + q * R := by positivity
  rw [div_eq_iff hd.ne']
  constructor <;> intro h <;> linarith

/-- The error against the context's own rate is the share not kept times the distance to the rate of
the rest. -/
theorem estimate_flat_error (q : ℝ) (m p : X → ℝ) (x : X) (hq : 0 ≤ q) (hm : 0 < m x)
    (hR : 0 < ∑ y, m y - m x) :
    estimate (flat q) m p x - p x
      = (1 - keep q (m x) (∑ y, m y - m x)) * (restRate m p x - p x) := by
  rw [estimate_flat_shrinks q m p x hq hm hR]
  ring

theorem estimate_flat_error_le (q : ℝ) (m p : X → ℝ) (x : X) (hq : 0 ≤ q) (hm : 0 < m x)
    (hR : 0 < ∑ y, m y - m x) :
    |estimate (flat q) m p x - p x| ≤ |restRate m p x - p x| := by
  rw [estimate_flat_error q m p x hq hm hR, abs_mul]
  obtain ⟨h0, h1⟩ := keep_mem_Icc q (m x) (∑ y, m y - m x) hq hm hR.le
  have : |1 - keep q (m x) (∑ y, m y - m x)| ≤ 1 := by
    rw [abs_le]
    constructor <;> linarith
  calc |1 - keep q (m x) (∑ y, m y - m x)| * |restRate m p x - p x|
      ≤ 1 * |restRate m p x - p x| := mul_le_mul_of_nonneg_right this (abs_nonneg _)
    _ = |restRate m p x - p x| := one_mul _

/-- The sign kept: with no blur a context that was met reads its own rate. -/
theorem estimate_flat_exact (m p : X → ℝ) (x : X) (hm : m x ≠ 0) :
    estimate (flat 0) m p x = p x := by
  rw [estimate_flat]
  field_simp

/-- The sign dropped: with full blur every context reads the rate of all contexts together. -/
theorem estimate_flat_dropped (m p : X → ℝ) (x : X) :
    estimate (flat 1) m p x = (∑ y, m y * p y) / ∑ y, m y := by
  rw [estimate_flat]
  congr 1 <;> ring

/-- A context never met reads the rate of the rest, whatever the blur: a blind code tells a new
context nothing that the shorter context does not tell. -/
theorem estimate_flat_unmet (q : ℝ) (m p : X → ℝ) (x : X) (hq : q ≠ 0) (hm : m x = 0)
    (hR : ∑ y, m y - m x ≠ 0) :
    estimate (flat q) m p x = restRate m p x := by
  rw [estimate_flat]
  unfold restRate
  rw [hm] at hR ⊢
  simp only [zero_mul, zero_add, sub_zero] at hR ⊢
  rw [mul_div_mul_left _ _ hq]

/-- The reading lies between the context's own rate and the rate of the rest. -/
theorem estimate_flat_between (q : ℝ) (m p : X → ℝ) (x : X) (hq : 0 ≤ q) (hm : 0 < m x)
    (hR : 0 < ∑ y, m y - m x) :
    min (p x) (restRate m p x) ≤ estimate (flat q) m p x
      ∧ estimate (flat q) m p x ≤ max (p x) (restRate m p x) := by
  rw [estimate_flat_shrinks q m p x hq hm hR]
  obtain ⟨h0, h1⟩ := keep_mem_Icc q (m x) (∑ y, m y - m x) hq hm hR.le
  set k := keep q (m x) (∑ y, m y - m x)
  have hmin1 : min (p x) (restRate m p x) ≤ p x := min_le_left _ _
  have hmin2 : min (p x) (restRate m p x) ≤ restRate m p x := min_le_right _ _
  have hmax1 : p x ≤ max (p x) (restRate m p x) := le_max_left _ _
  have hmax2 : restRate m p x ≤ max (p x) (restRate m p x) := le_max_right _ _
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left hmin1 h0, mul_le_mul_of_nonneg_left hmin2 (sub_nonneg.mpr h1)]
  · nlinarith [mul_le_mul_of_nonneg_left hmax1 h0, mul_le_mul_of_nonneg_left hmax2 (sub_nonneg.mpr h1)]

end IlmTheory.Blind
