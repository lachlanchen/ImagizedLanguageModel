import IlmTheory.Information
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Learned corrections to a competent local predictor

The candidate model of the brief is an exponential tilt (a product of experts)
`q_r(y) ∝ q₀(y | L) · exp r(y, L, D)`. We prove:

* `tilt_support` : a tilt can never create support. A finite word table that
  gives an unseen spelling zero mass keeps it at zero for every finite `r`.
* `gain_le_kl` : whatever `r` is, the log-loss improvement over `q₀` is at most
  `KL(p ‖ q₀)` for the truth `p` the tilt is evaluated on.
* `tilt_attains` : with full support the optimal correction `r = log (p/q₀)`
  recovers the truth exactly, so the bound is tight.
* `compensation` : averaging over pages `D`,
  `E_D KL(p(·|L,D) ‖ q₀) = KL(p(·|L) ‖ q₀) + I(Y ; D | L)`.
  Hence a page-aware tilt can gain at most *local misfit + page information*
  while a page-blind tilt (trained with an exchanged page) can gain at most the
  local misfit (`blind_gain_le`). The difference between the two optimal arms is
  exactly the conditional mutual information carried by the earlier page.
* `presence_gain` : a correction that only knows *whether* a word is on the page
  (one bonus `β` for every visible word) gains exactly
  `KL(π ‖ m) − KL(π ‖ m_β)` where `π` is the true visible rate and `m` the base
  model's visible mass. Presence alone is worth at most a binary KL.
* `mixture_novel_bound` : mixing a positive spelling route restores support with
  an explicit worst-case price.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

variable {Y : Type*} [Fintype Y]

/-- Partition function of the tilt. -/
noncomputable def partition (q₀ r : Y → ℝ) : ℝ := ∑ y, q₀ y * Real.exp (r y)

/-- Exponentially tilted base predictor. -/
noncomputable def tilt (q₀ r : Y → ℝ) (y : Y) : ℝ := q₀ y * Real.exp (r y) / partition q₀ r

theorem tilt_support (q₀ r : Y → ℝ) (y : Y) (h : q₀ y = 0) : tilt q₀ r y = 0 := by
  simp [tilt, h]

lemma partition_pos (q₀ r : Y → ℝ) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) :
    0 < partition q₀ r := by
  obtain ⟨y, hy⟩ : ∃ y, 0 < q₀ y := by
    by_contra h
    push_neg at h
    have : ∑ y, q₀ y ≤ 0 := Finset.sum_nonpos fun y _ => h y
    linarith
  exact lt_of_lt_of_le (mul_pos hy (Real.exp_pos _))
    (Finset.single_le_sum (f := fun y => q₀ y * Real.exp (r y))
      (fun y _ => mul_nonneg (hq y) (Real.exp_pos _).le) (Finset.mem_univ y))

lemma tilt_nonneg (q₀ r : Y → ℝ) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) (y : Y) :
    0 ≤ tilt q₀ r y :=
  div_nonneg (mul_nonneg (hq y) (Real.exp_pos _).le) (partition_pos q₀ r hq hq1).le

lemma tilt_pos (q₀ r : Y → ℝ) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) (y : Y)
    (h : 0 < q₀ y) : 0 < tilt q₀ r y :=
  div_pos (mul_pos h (Real.exp_pos _)) (partition_pos q₀ r hq hq1)

lemma tilt_sum (q₀ r : Y → ℝ) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) :
    ∑ y, tilt q₀ r y = 1 := by
  unfold tilt
  rw [← Finset.sum_div]
  exact div_self (partition_pos q₀ r hq hq1).ne'

/-- **Upper bound on any learned correction.** -/
theorem gain_le_kl (p q₀ r : Y → ℝ) (hp : ∀ y, 0 ≤ p y) (hp1 : ∑ y, p y = 1)
    (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) (hs : ∀ y, 0 < p y → 0 < q₀ y) :
    crossEntropy p q₀ - crossEntropy p (tilt q₀ r) ≤ kl p q₀ := by
  have h1 := crossEntropy_eq p q₀ hs hp
  have h2 := crossEntropy_ge_entropy p (tilt q₀ r) hp (tilt_nonneg q₀ r hq hq1)
    (fun y hy => tilt_pos q₀ r hq hq1 y (hs y hy)) hp1 (tilt_sum q₀ r hq hq1).le
  linarith

/-- **Tightness.** With full support the correction `log (p / q₀)` is exact. -/
theorem tilt_attains (p q₀ : Y → ℝ) (hp : ∀ y, 0 < p y) (hp1 : ∑ y, p y = 1)
    (hq : ∀ y, 0 < q₀ y) : tilt q₀ (fun y => Real.log (p y / q₀ y)) = p := by
  funext y
  have hz : partition q₀ (fun y => Real.log (p y / q₀ y)) = 1 := by
    unfold partition
    rw [← hp1]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [Real.exp_log (div_pos (hp y) (hq y))]
    field_simp [(hq y).ne']
  unfold tilt
  rw [hz, Real.exp_log (div_pos (hp y) (hq y))]
  field_simp [(hq y).ne']

/-- Per-instance identity for one bonus on a visible set `V`:
`−log q_β(y) = −log q₀(y) − β·[y ∈ V] + log Z`. -/
theorem presence_tilt_loss [DecidableEq Y] (q₀ : Y → ℝ) (V : Finset Y) (β : ℝ)
    (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) (y : Y) (hy : 0 < q₀ y) :
    -Real.log (tilt q₀ (fun z => if z ∈ V then β else 0) y) =
      -Real.log (q₀ y) - (if y ∈ V then β else 0) +
        Real.log (partition q₀ (fun z => if z ∈ V then β else 0)) := by
  unfold tilt
  have hz := partition_pos q₀ (fun z => if z ∈ V then β else 0) hq hq1
  rw [Real.log_div (mul_pos hy (Real.exp_pos _)).ne' hz.ne',
    Real.log_mul hy.ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

/-- The partition function of a presence bonus: `Z = (1 − m) + m e^β`. -/
theorem presence_partition [DecidableEq Y] (q₀ : Y → ℝ) (V : Finset Y) (β : ℝ)
    (hq1 : ∑ y, q₀ y = 1) :
    partition q₀ (fun z => if z ∈ V then β else 0) =
      (1 - ∑ y in V, q₀ y) + (∑ y in V, q₀ y) * Real.exp β := by
  unfold partition
  have hsplit := Finset.sum_filter_add_sum_filter_not (s := univ) (p := fun y => y ∈ V)
    (f := fun y => q₀ y * Real.exp (if y ∈ V then β else 0))
  have hV : univ.filter (fun y => y ∈ V) = V := by ext; simp
  have hVc : ∑ y in univ.filter (fun y => y ∉ V), q₀ y = 1 - ∑ y in V, q₀ y := by
    have := Finset.sum_filter_add_sum_filter_not (s := univ) (p := fun y => y ∈ V) (f := q₀)
    rw [hV, hq1] at this; linarith
  rw [← hsplit, hV]
  have e1 : ∑ y in V, q₀ y * Real.exp (if y ∈ V then β else 0) = (∑ y in V, q₀ y) * Real.exp β := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun y hy => by simp [hy]
  have e2 : ∑ y in univ.filter (fun y => y ∉ V), q₀ y * Real.exp (if y ∈ V then β else 0) =
      ∑ y in univ.filter (fun y => y ∉ V), q₀ y :=
    Finset.sum_congr rfl fun y hy => by simp at hy; simp [hy]
  rw [e1, e2, hVc]; ring

/-- Binary relative entropy `KL(Bern a ‖ Bern b)`. -/
noncomputable def bkl (a b : ℝ) : ℝ := a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b))

theorem bkl_nonneg (a b : ℝ) (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hb0 : 0 < b) (hb1 : b < 1) :
    0 ≤ bkl a b := by
  have h1 := gibbs_term ha0 hb0.le (fun _ => hb0)
  have h2 := gibbs_term (sub_nonneg.mpr ha1) (sub_pos.mpr hb1).le (fun _ => sub_pos.mpr hb1)
  unfold bkl; linarith

/-- **Presence is worth at most a binary KL.** With true visible rate `π` and
base visible mass `m`, a uniform presence bonus `β` gains exactly
`KL(π‖m) − KL(π‖m_β)`, `m_β = m e^β / Z`. The optimum `m_β = π` gains `KL(π‖m)`. -/
theorem presence_gain (π m β : ℝ) (hπ0 : 0 < π) (hπ1 : π < 1) (hm0 : 0 < m) (hm1 : m < 1) :
    π * β - Real.log (1 - m + m * Real.exp β) =
      bkl π m - bkl π (m * Real.exp β / (1 - m + m * Real.exp β)) := by
  set Z := 1 - m + m * Real.exp β with hZ
  have hZpos : 0 < Z := by have := Real.exp_pos β; nlinarith
  have hmb : 0 < m * Real.exp β := mul_pos hm0 (Real.exp_pos β)
  have hcomp : 1 - m * Real.exp β / Z = (1 - m) / Z := by
    field_simp; ring
  unfold bkl
  rw [hcomp]
  have a1 : Real.log (π / m) - Real.log (π / (m * Real.exp β / Z)) = β - Real.log Z := by
    rw [Real.log_div hπ0.ne' hm0.ne', Real.log_div hπ0.ne' (div_pos hmb hZpos).ne',
      Real.log_div hmb.ne' hZpos.ne', Real.log_mul hm0.ne' (Real.exp_pos β).ne', Real.log_exp]
    ring
  have hq : 0 < 1 - π := sub_pos.mpr hπ1
  have hr : 0 < 1 - m := sub_pos.mpr hm1
  have a2 : Real.log ((1 - π) / (1 - m)) - Real.log ((1 - π) / ((1 - m) / Z)) = -Real.log Z := by
    rw [Real.log_div hq.ne' hr.ne', Real.log_div hq.ne' (div_pos hr hZpos).ne',
      Real.log_div hr.ne' hZpos.ne']
    ring
  have : π * Real.log (π / m) + (1 - π) * Real.log ((1 - π) / (1 - m)) -
      (π * Real.log (π / (m * Real.exp β / Z)) + (1 - π) * Real.log ((1 - π) / ((1 - m) / Z))) =
      π * (β - Real.log Z) + (1 - π) * (-Real.log Z) := by
    rw [← a1, ← a2]; ring
  rw [this]; ring

theorem presence_gain_le (π m β : ℝ) (hπ0 : 0 < π) (hπ1 : π < 1) (hm0 : 0 < m) (hm1 : m < 1) :
    π * β - Real.log (1 - m + m * Real.exp β) ≤ bkl π m := by
  rw [presence_gain π m β hπ0 hπ1 hm0 hm1]
  have hZpos : 0 < 1 - m + m * Real.exp β := by have := Real.exp_pos β; nlinarith
  have hmb : 0 < m * Real.exp β := mul_pos hm0 (Real.exp_pos β)
  have hlt : m * Real.exp β / (1 - m + m * Real.exp β) < 1 := by
    rw [div_lt_one hZpos]; linarith
  linarith [bkl_nonneg π _ hπ0.le hπ1.le (div_pos hmb hZpos) hlt]

/-- The optimal presence bonus `β* = log (π(1−m) / (m(1−π)))` makes the
tilted visible mass equal to the true visible rate, attaining `KL(π‖m)`. -/
theorem presence_optimal (π m : ℝ) (hπ0 : 0 < π) (hπ1 : π < 1) (hm0 : 0 < m) (hm1 : m < 1) :
    let β := Real.log (π * (1 - m) / (m * (1 - π)))
    m * Real.exp β / (1 - m + m * Real.exp β) = π := by
  intro β
  have hq : 0 < 1 - π := sub_pos.mpr hπ1
  have hr : 0 < 1 - m := sub_pos.mpr hm1
  have he : Real.exp β = π * (1 - m) / (m * (1 - π)) :=
    Real.exp_log (div_pos (mul_pos hπ0 hr) (mul_pos hm0 hq))
  rw [he]
  field_simp
  ring

/-- **A mixture cannot sharpen.** An additive mixture of two experts (the
present copy-or-spell writer, or kNN-style interpolation with counts) never
gives a word more probability than its better component, so it cannot beat
both when each is only moderately confident in the right word. A product of
experts (`tilt`) can. -/
theorem mixture_le_max (a b lam : ℝ) (h0 : 0 ≤ lam) (h1 : lam ≤ 1) :
    (1 - lam) * a + lam * b ≤ max a b := by
  have ha := le_max_left a b
  have hb := le_max_right a b
  nlinarith

/-- A product of experts can exceed both factors: with base mass `a` and a
positive evidence weight `e^r > 1/Z`, the tilted mass is larger than `a`. -/
theorem tilt_can_sharpen (q₀ r : Y → ℝ) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1)
    (y : Y) (hy : 0 < q₀ y) (hr : partition q₀ r < Real.exp (r y)) :
    q₀ y < tilt q₀ r y := by
  unfold tilt
  have hz := partition_pos q₀ r hq hq1
  rw [lt_div_iff hz]
  exact mul_lt_mul_of_pos_left hr hy

/-! ## Using the page: the compensation identity -/

section Pages

variable {D : Type*} [Fintype D]

/-- Mixture of page-conditional predictions: `p(y | L) = Σ_d w(d) p(y | L, d)`. -/
def pageMix (w : D → ℝ) (p : D → Y → ℝ) (y : Y) : ℝ := ∑ d, w d * p d y

/-- `I(Y ; D | L = l)` as the expected divergence from the page mixture. -/
noncomputable def pageInfo (w : D → ℝ) (p : D → Y → ℝ) : ℝ :=
  ∑ d, w d * kl (p d) (pageMix w p)

lemma le_pageMix (w : D → ℝ) (p : D → Y → ℝ) (hw : ∀ d, 0 ≤ w d) (hp : ∀ d y, 0 ≤ p d y)
    (d : D) (y : Y) : w d * p d y ≤ pageMix w p y :=
  Finset.single_le_sum (f := fun d => w d * p d y) (fun d _ => mul_nonneg (hw d) (hp d y))
    (Finset.mem_univ d)

/-- **Compensation identity.**
`Σ_d w(d) KL(p_d ‖ q₀) = KL(p̄ ‖ q₀) + I(Y;D)` with `p̄ = Σ_d w(d) p_d`. -/
theorem compensation (w : D → ℝ) (p : D → Y → ℝ) (q₀ : Y → ℝ)
    (hw : ∀ d, 0 ≤ w d) (hp : ∀ d y, 0 ≤ p d y)
    (hs : ∀ y, 0 < pageMix w p y → 0 < q₀ y) :
    ∑ d, w d * kl (p d) q₀ = kl (pageMix w p) q₀ + pageInfo w p := by
  unfold pageInfo kl
  have hmix : ∑ y, pageMix w p y * Real.log (pageMix w p y / q₀ y) =
      ∑ d, w d * ∑ y, p d y * Real.log (pageMix w p y / q₀ y) := by
    unfold pageMix
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun y _ => by ring
  rw [hmix, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [← mul_add, ← Finset.sum_add_distrib]
  rcases (hw d).lt_or_eq with hwd | hwd
  · congr 1
    refine Finset.sum_congr rfl fun y _ => ?_
    rcases (hp d y).lt_or_eq with h | h
    · have hm : 0 < pageMix w p y := lt_of_lt_of_le (mul_pos hwd h) (le_pageMix w p hw hp d y)
      have hq := hs y hm
      rw [Real.log_div h.ne' hq.ne', Real.log_div hm.ne' hq.ne', Real.log_div h.ne' hm.ne']
      ring
    · rw [← h]; simp
  · rw [← hwd]; simp

/-- Expected log-loss of a page-*blind* predictor equals its log-loss on the
mixture. This is why exchanging the page cannot be used to fake page use. -/
theorem blind_loss (w : D → ℝ) (p : D → Y → ℝ) (q : Y → ℝ) :
    ∑ d, w d * crossEntropy (p d) q = crossEntropy (pageMix w p) q := by
  unfold crossEntropy pageMix
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun y _ => Finset.sum_congr rfl fun d _ => by ring

/-- **Page-blind ceiling.** A correction that does not depend on the page can
gain at most the local misfit `KL(p(·|L) ‖ q₀)`. -/
theorem blind_gain_le (w : D → ℝ) (p : D → Y → ℝ) (q₀ r : Y → ℝ)
    (hw : ∀ d, 0 ≤ w d) (hw1 : ∑ d, w d = 1) (hp : ∀ d y, 0 ≤ p d y)
    (hp1 : ∀ d, ∑ y, p d y = 1) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1)
    (hs : ∀ y, 0 < pageMix w p y → 0 < q₀ y) :
    ∑ d, w d * (crossEntropy (p d) q₀ - crossEntropy (p d) (tilt q₀ r)) ≤
      kl (pageMix w p) q₀ := by
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, blind_loss, blind_loss]
  apply gain_le_kl _ _ _ (fun y => Finset.sum_nonneg fun d _ => mul_nonneg (hw d) (hp d y))
    _ hq hq1 hs
  rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum, hp1, mul_one, hw1]

/-- Support of the base predictor on every page implies support on the mixture. -/
lemma mix_support (w : D → ℝ) (p : D → Y → ℝ) (q₀ : Y → ℝ)
    (hp : ∀ d y, 0 ≤ p d y)
    (hsd : ∀ d y, 0 < p d y → 0 < q₀ y) : ∀ y, 0 < pageMix w p y → 0 < q₀ y := by
  intro y hy
  by_contra hneg
  have hall : ∀ d, w d * p d y = 0 := by
    intro d
    rcases (hp d y).lt_or_eq with h | h
    · exact absurd (hsd d y h) hneg
    · rw [← h, mul_zero]
  have : pageMix w p y = 0 := by unfold pageMix; simp [hall]
  linarith

/-- **Page-aware ceiling.** A correction `r_d` that reads the page can gain at
most `KL(p(·|L) ‖ q₀) + I(Y ; D | L)`; with full support both ceilings are
attained (`tilt_attains`), so the optimal aware-minus-blind gap is exactly the
information in the earlier page. -/
theorem aware_gain_le (w : D → ℝ) (p : D → Y → ℝ) (q₀ : Y → ℝ) (r : D → Y → ℝ)
    (hw : ∀ d, 0 ≤ w d) (hp : ∀ d y, 0 ≤ p d y)
    (hp1 : ∀ d, ∑ y, p d y = 1) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1)
    (hsd : ∀ d y, 0 < p d y → 0 < q₀ y) :
    ∑ d, w d * (crossEntropy (p d) q₀ - crossEntropy (p d) (tilt q₀ (r d))) ≤
      kl (pageMix w p) q₀ + pageInfo w p := by
  rw [← compensation w p q₀ hw hp (mix_support w p q₀ hp hsd)]
  exact Finset.sum_le_sum fun d _ => mul_le_mul_of_nonneg_left
    (gain_le_kl _ _ _ (hp d) (hp1 d) hq hq1 (hsd d)) (hw d)

/-- **The page-use gap is the page information.** With full support, the best
page-aware correction minus the best page-blind correction gains exactly
`I(Y ; D | L)`. -/
theorem optimal_gap (w : D → ℝ) (p : D → Y → ℝ) (q₀ : Y → ℝ)
    (hw : ∀ d, 0 ≤ w d) (hw1 : ∑ d, w d = 1) (hp : ∀ d y, 0 < p d y)
    (hp1 : ∀ d, ∑ y, p d y = 1) (hq : ∀ y, 0 < q₀ y) :
    (∑ d, w d * (crossEntropy (p d) q₀ -
        crossEntropy (p d) (tilt q₀ (fun y => Real.log (p d y / q₀ y))))) -
      (∑ d, w d * (crossEntropy (p d) q₀ -
        crossEntropy (p d) (tilt q₀ (fun y => Real.log (pageMix w p y / q₀ y))))) =
      pageInfo w p := by
  have hmixpos : ∀ y, 0 < pageMix w p y := by
    intro y
    obtain ⟨d, hd⟩ : ∃ d, 0 < w d := by
      by_contra h; push_neg at h
      have : ∑ d, w d ≤ 0 := Finset.sum_nonpos fun d _ => h d
      linarith
    exact lt_of_lt_of_le (mul_pos hd (hp d y)) (le_pageMix w p hw (fun d y => (hp d y).le) d y)
  have hmix1 : ∑ y, pageMix w p y = 1 := by
    unfold pageMix; rw [Finset.sum_comm]; simp_rw [← Finset.mul_sum, hp1, mul_one, hw1]
  simp_rw [tilt_attains _ _ (hp _) (hp1 _) hq, tilt_attains _ _ hmixpos hmix1 hq]
  have hmixent : ∀ d, crossEntropy (p d) (pageMix w p) = entropy (p d) + kl (p d) (pageMix w p) :=
    fun d => crossEntropy_eq _ _ (fun y _ => hmixpos y) (fun y => (hp d y).le)
  unfold pageInfo
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [hmixent d]
  unfold entropy
  ring

/-- **Exchanging the page overstates page information.** For the Bayes
predictor, the expected log-loss increase when the true earlier page is
replaced by an independent donor page equals
`I(Y ; D | L) + E_{D'} KL(p(·|L) ‖ p(·|L, D'))`, which is at least the
information. The exchange control used so far is therefore an upper estimate
of page use, and in addition it can delete a copied target. -/
theorem exchange_gap (w : D → ℝ) (p : D → Y → ℝ) (hw : ∀ d, 0 ≤ w d) (hw1 : ∑ d, w d = 1)
    (hp : ∀ d y, 0 < p d y) :
    (∑ d', w d' * crossEntropy (pageMix w p) (p d')) - ∑ d, w d * entropy (p d) =
      pageInfo w p + ∑ d', w d' * kl (pageMix w p) (p d') := by
  have hmixpos : ∀ y, 0 < pageMix w p y := by
    intro y
    obtain ⟨d, hd⟩ : ∃ d, 0 < w d := by
      by_contra h; push_neg at h
      have : ∑ d, w d ≤ 0 := Finset.sum_nonpos fun d _ => h d
      linarith
    exact lt_of_lt_of_le (mul_pos hd (hp d y)) (le_pageMix w p hw (fun d y => (hp d y).le) d y)
  have h1 : ∀ d', crossEntropy (pageMix w p) (p d') = entropy (pageMix w p) + kl (pageMix w p) (p d') :=
    fun d' => crossEntropy_eq _ _ (fun y _ => hp d' y) (fun y => (hmixpos y).le)
  have h2 : ∀ d, crossEntropy (p d) (pageMix w p) = entropy (p d) + kl (p d) (pageMix w p) :=
    fun d => crossEntropy_eq _ _ (fun y _ => hmixpos y) (fun y => (hp d y).le)
  have hH : ∑ d, w d * crossEntropy (p d) (pageMix w p) = entropy (pageMix w p) := by
    rw [blind_loss]; rfl
  have hinfo : pageInfo w p = entropy (pageMix w p) - ∑ d, w d * entropy (p d) := by
    unfold pageInfo
    rw [← hH, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun d _ => ?_
    rw [h2 d]; ring
  simp_rw [h1, mul_add]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, hw1, hinfo]
  ring

end Pages

/-- **Restoring support.** Mixing a strictly positive spelling route `s` with
weight `ε` bounds the log-loss of every spelling, including ones the tilt or a
word table gives zero mass: `−log q(y) ≤ −log ε − log s(y)`, while the
price on a word the tilt already covers is at most `−log (1−ε)`. -/
theorem mixture_novel_bound (t s : ℝ) (ε : ℝ) (ht : 0 ≤ t) (hs : 0 < s)
    (hε0 : 0 < ε) (hε1 : ε < 1) :
    -Real.log ((1 - ε) * t + ε * s) ≤ -Real.log ε - Real.log s ∧
      (0 < t → -Real.log ((1 - ε) * t + ε * s) ≤ -Real.log (1 - ε) - Real.log t) := by
  constructor
  · have : ε * s ≤ (1 - ε) * t + ε * s := by nlinarith
    have := Real.log_le_log (mul_pos hε0 hs) this
    rw [Real.log_mul hε0.ne' hs.ne'] at this; linarith
  · intro htp
    have h1 : 0 < 1 - ε := sub_pos.mpr hε1
    have : (1 - ε) * t ≤ (1 - ε) * t + ε * s := by nlinarith
    have := Real.log_le_log (mul_pos h1 htp) this
    rw [Real.log_mul h1.ne' htp.ne'] at this; linarith

end IlmTheory
