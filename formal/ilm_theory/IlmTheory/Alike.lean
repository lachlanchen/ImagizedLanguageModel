import Mathlib

/-!
# Counting over contexts that are alike

A learner that counts what followed a context has nothing to say of a context it has not met. One way
to give it something to say, without changing how it learns, is to count in cells addressed by a coarse
code of the context, drawn at random from a family of codes, and to keep several such tables. This file
says what such tables hold.

`likeness w code x y` is the chance that two contexts receive the same code when the code is drawn with
weights `w`.

* `likeness_self`, `likeness_symm`, `likeness_nonneg`, `likeness_le_one`: it is one for a context and
  itself, symmetric, and between nought and one.
* `unlikeness_triangle`: the chance of being told apart, `1 − likeness`, obeys the triangle inequality:
  it is a distance between contexts.
* `likeness_posSemidef`, `likeness_quadratic`: it is a positive semidefinite kernel; the quadratic form
  is the mean, over codes, of the sum over cells of the squared total in each cell.
* `expected_cell_count`: the count a context finds in its cell is, on average over codes, the sum of the
  counts of all contexts, each weighted by its likeness to this one.
* `likeness_prod`: two codes drawn independently and used together have the product of their
  likenesses; `likeness_prod_le`: so a finer code shares less.
* `likeness_bit_sampling`: a code that reads one coordinate, chosen at random, of an image of `d` bits
  gives two images the likeness `1 − (Hamming distance) / d`.

What a context reads from such cells, when context `y` was met `m y` times and the answer followed it at
the rate `p y`, is `estimate K m p x`, a mean of the rates weighted by likeness and by how often each
context was met.

* `estimate_sub`, `estimate_error_le`: its error at `x` is the weighted mean of `p y − p x`, at most the
  weighted mean of the absolute differences.
* `estimate_error_le_of_alike`: if every context that shares evidence with `x` has a rate within `ε` of
  that of `x`, the estimate is within `ε`; `estimate_exact_of_same`: with `ε = 0` it is exact.
* `estimate_mem_Icc`: the estimate lies between the least and the greatest rate that contributes.
* `likeness_of_injective`, `evidence_exact`, `evidence_exact_unmet`: a code that tells every two
  contexts apart gives a context never met no evidence at all;
* `evidence_pos_of_like`: a coarse code gives it evidence as soon as one context that was met is like it.
* `blurred_between`, `evidence_ge_self`, `evidence_mono`, `estimate_error_le_of_finer`: a context whose
  farthest sign is blurred stands between the context without that sign and the context with it: at
  least the evidence of the longer, at most the evidence of the shorter, and its error is held by the
  bound of the shorter.
* `likeness_single_zero_or_one`, `likeness_single_trans`: one fixed code, a class, makes likeness all or
  nothing and transitive; `likeness_between`: a family of codes grades it.
-/

namespace IlmTheory.Alike

open Finset

set_option linter.unusedSectionVars false

variable {X C H : Type*} [Fintype X] [Fintype H] [DecidableEq C]

/-- The chance that two contexts receive the same code, when a code is drawn with weights `w`. -/
noncomputable def likeness (w : H → ℝ) (code : H → X → C) (x y : X) : ℝ :=
  ∑ h, w h * (if code h x = code h y then 1 else 0)

theorem likeness_self (w : H → ℝ) (code : H → X → C) (hw : ∑ h, w h = 1) (x : X) :
    likeness w code x x = 1 := by
  simp [likeness, hw]

theorem likeness_symm (w : H → ℝ) (code : H → X → C) (x y : X) :
    likeness w code x y = likeness w code y x := by
  unfold likeness
  refine Finset.sum_congr rfl fun h _ => ?_
  by_cases e : code h x = code h y
  · rw [if_pos e, if_pos e.symm]
  · rw [if_neg e, if_neg (fun e' => e e'.symm)]

theorem likeness_nonneg (w : H → ℝ) (code : H → X → C) (hw0 : ∀ h, 0 ≤ w h) (x y : X) :
    0 ≤ likeness w code x y := by
  unfold likeness
  refine Finset.sum_nonneg fun h _ => ?_
  split_ifs
  · simpa using hw0 h
  · simp

theorem likeness_le_one (w : H → ℝ) (code : H → X → C) (hw0 : ∀ h, 0 ≤ w h) (hw : ∑ h, w h = 1)
    (x y : X) : likeness w code x y ≤ 1 := by
  unfold likeness
  calc ∑ h, w h * (if code h x = code h y then (1 : ℝ) else 0) ≤ ∑ h, w h := by
        refine Finset.sum_le_sum fun h _ => ?_
        split_ifs
        · simp
        · simpa using hw0 h
    _ = 1 := hw

/-- The chance of being told apart is a distance: it obeys the triangle inequality. -/
theorem unlikeness_triangle (w : H → ℝ) (code : H → X → C) (hw0 : ∀ h, 0 ≤ w h) (hw : ∑ h, w h = 1)
    (x y z : X) :
    1 - likeness w code x z ≤ (1 - likeness w code x y) + (1 - likeness w code y z) := by
  have key : likeness w code x y + likeness w code y z - likeness w code x z ≤ 1 := by
    unfold likeness
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine le_trans (b := ∑ h, w h) (Finset.sum_le_sum fun h _ => ?_) hw.le
    by_cases e1 : code h x = code h y
    · by_cases e2 : code h y = code h z
      · have e3 : code h x = code h z := e1.trans e2
        rw [if_pos e1, if_pos e2, if_pos e3]
        linarith [hw0 h]
      · have e3 : ¬ code h x = code h z := fun e => e2 (e1.symm.trans e)
        rw [if_pos e1, if_neg e2, if_neg e3]
        linarith [hw0 h]
    · by_cases e2 : code h y = code h z
      · have e3 : ¬ code h x = code h z := fun e => e1 (e.trans e2.symm)
        rw [if_neg e1, if_pos e2, if_neg e3]
        linarith [hw0 h]
      · by_cases e3 : code h x = code h z
        · rw [if_neg e1, if_neg e2, if_pos e3]
          linarith [hw0 h]
        · rw [if_neg e1, if_neg e2, if_neg e3]
          linarith [hw0 h]
  linarith

/-- Under one code, the weights of two contexts multiplied where they share a cell and summed, are the
sum over cells of the squared total of each cell. -/
theorem cell_square [Fintype C] (code : X → C) (a : X → ℝ) :
    ∑ x, ∑ y, a x * a y * (if code x = code y then (1 : ℝ) else 0)
      = ∑ c, (∑ x, if code x = c then a x else 0) ^ 2 := by
  have h1 : ∀ x y, a x * a y * (if code x = code y then (1 : ℝ) else 0)
      = ∑ c, (if code x = c then a x else 0) * (if code y = c then a y else 0) := by
    intro x y
    rw [Finset.sum_eq_single (code x)]
    · by_cases e : code x = code y
      · rw [if_pos e, if_pos rfl, if_pos e.symm]
        ring
      · rw [if_neg e, if_pos rfl, if_neg (fun e' => e e'.symm)]
        ring
    · intro c _ hc
      rw [if_neg (fun e => hc e.symm)]
      ring
    · intro hx
      exact absurd (Finset.mem_univ _) hx
  calc ∑ x, ∑ y, a x * a y * (if code x = code y then (1 : ℝ) else 0)
      = ∑ x, ∑ y, ∑ c, (if code x = c then a x else 0) * (if code y = c then a y else 0) :=
        Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => h1 x y
    _ = ∑ x, ∑ c, ∑ y, (if code x = c then a x else 0) * (if code y = c then a y else 0) :=
        Finset.sum_congr rfl fun x _ => Finset.sum_comm
    _ = ∑ c, ∑ x, ∑ y, (if code x = c then a x else 0) * (if code y = c then a y else 0) :=
        Finset.sum_comm
    _ = ∑ c, (∑ x, if code x = c then a x else 0) ^ 2 := by
        refine Finset.sum_congr rfl fun c _ => ?_
        rw [pow_two, Finset.sum_mul_sum]

/-- The quadratic form of likeness is the mean over codes of the squared cell totals. -/
theorem likeness_quadratic [Fintype C] (w : H → ℝ) (code : H → X → C) (a : X → ℝ) :
    ∑ x, ∑ y, a x * a y * likeness w code x y
      = ∑ h, w h * ∑ c, (∑ x, if code h x = c then a x else 0) ^ 2 := by
  unfold likeness
  calc ∑ x, ∑ y, a x * a y * ∑ h, w h * (if code h x = code h y then (1 : ℝ) else 0)
      = ∑ x, ∑ y, ∑ h, w h * (a x * a y * (if code h x = code h y then (1 : ℝ) else 0)) := by
        refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun h _ => by ring
    _ = ∑ x, ∑ h, ∑ y, w h * (a x * a y * (if code h x = code h y then (1 : ℝ) else 0)) :=
        Finset.sum_congr rfl fun x _ => Finset.sum_comm
    _ = ∑ h, ∑ x, ∑ y, w h * (a x * a y * (if code h x = code h y then (1 : ℝ) else 0)) :=
        Finset.sum_comm
    _ = ∑ h, w h * ∑ c, (∑ x, if code h x = c then a x else 0) ^ 2 := by
        refine Finset.sum_congr rfl fun h _ => ?_
        rw [← cell_square (code h) a, Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [Finset.mul_sum]

/-- Likeness is a positive semidefinite kernel. -/
theorem likeness_posSemidef [Fintype C] (w : H → ℝ) (code : H → X → C) (hw0 : ∀ h, 0 ≤ w h)
    (a : X → ℝ) : 0 ≤ ∑ x, ∑ y, a x * a y * likeness w code x y := by
  rw [likeness_quadratic]
  exact Finset.sum_nonneg fun h _ =>
    mul_nonneg (hw0 h) (Finset.sum_nonneg fun c _ => sq_nonneg _)

/-- The count that a context finds in its cell is, on average over codes, the sum of all contexts'
counts weighted by their likeness to it. -/
theorem expected_cell_count (w : H → ℝ) (code : H → X → C) (n : X → ℝ) (x : X) :
    ∑ h, w h * (∑ y, if code h x = code h y then n y else 0) = ∑ y, likeness w code x y * n y := by
  unfold likeness
  calc ∑ h, w h * (∑ y, if code h x = code h y then n y else 0)
      = ∑ h, ∑ y, w h * (if code h x = code h y then (1 : ℝ) else 0) * n y := by
        refine Finset.sum_congr rfl fun h _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun y _ => ?_
        split_ifs <;> ring
    _ = ∑ y, ∑ h, w h * (if code h x = code h y then (1 : ℝ) else 0) * n y := Finset.sum_comm
    _ = ∑ y, (∑ h, w h * (if code h x = code h y then (1 : ℝ) else 0)) * n y :=
        Finset.sum_congr rfl fun y _ => (Finset.sum_mul _ _ _).symm

/-- Two codes drawn independently and used together: their likenesses multiply. -/
theorem likeness_prod {H₂ C₂ : Type*} [Fintype H₂] [DecidableEq C₂] (w₁ : H → ℝ) (w₂ : H₂ → ℝ)
    (c₁ : H → X → C) (c₂ : H₂ → X → C₂) (x y : X) :
    likeness (fun h : H × H₂ => w₁ h.1 * w₂ h.2) (fun h x => (c₁ h.1 x, c₂ h.2 x)) x y
      = likeness w₁ c₁ x y * likeness w₂ c₂ x y := by
  unfold likeness
  rw [Fintype.sum_prod_type, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun h₁ _ => Finset.sum_congr rfl fun h₂ _ => ?_
  dsimp only
  by_cases e1 : c₁ h₁ x = c₁ h₁ y
  · by_cases e2 : c₂ h₂ x = c₂ h₂ y
    · rw [if_pos e1, if_pos e2, if_pos (by rw [e1, e2])]
      ring
    · rw [if_pos e1, if_neg e2, if_neg (fun e => e2 (Prod.mk.inj e).2)]
      ring
  · rw [if_neg e1, if_neg (fun e => e1 (Prod.mk.inj e).1)]
    ring

/-- A finer code shares less. -/
theorem likeness_prod_le {H₂ C₂ : Type*} [Fintype H₂] [DecidableEq C₂] (w₁ : H → ℝ) (w₂ : H₂ → ℝ)
    (c₁ : H → X → C) (c₂ : H₂ → X → C₂) (h1 : ∀ h, 0 ≤ w₁ h) (h2 : ∀ h, 0 ≤ w₂ h)
    (s2 : ∑ h, w₂ h = 1) (x y : X) :
    likeness (fun h : H × H₂ => w₁ h.1 * w₂ h.2) (fun h x => (c₁ h.1 x, c₂ h.2 x)) x y
      ≤ likeness w₁ c₁ x y := by
  rw [likeness_prod]
  have a := likeness_nonneg w₁ c₁ h1 x y
  have b := likeness_le_one w₂ c₂ h2 s2 x y
  nlinarith

/-- A code that reads one coordinate, chosen at random, of an image of `d` bits. -/
theorem likeness_bit_sampling {d : ℕ} (hd : 0 < d) (x y : Fin d → Bool) :
    likeness (fun _ : Fin d => (1 : ℝ) / d) (fun i (v : Fin d → Bool) => v i) x y
      = 1 - (hammingDist x y : ℝ) / d := by
  unfold likeness
  rw [← Finset.mul_sum]
  have h1 : (∑ i : Fin d, (if x i = y i then (1 : ℝ) else 0))
      = ((univ.filter fun i => x i = y i).card : ℝ) := by
    rw [Finset.sum_boole]
  have h2 : (univ.filter fun i => x i = y i).card + hammingDist x y = d := by
    have h := Finset.filter_card_add_filter_neg_card_eq_card (s := (univ : Finset (Fin d)))
      (fun i => x i = y i)
    simpa [hammingDist] using h
  have h3 : ((univ.filter fun i => x i = y i).card : ℝ) = d - hammingDist x y := by
    have : ((univ.filter fun i => x i = y i).card : ℝ) + hammingDist x y = d := by exact_mod_cast h2
    linarith
  rw [h1, h3]
  have hd' : (d : ℝ) ≠ 0 := by positivity
  field_simp

/-! ### What a context reads from cells counted over like contexts -/

/-- The evidence a context finds: how often the contexts like it were met, weighted by likeness. -/
noncomputable def evidence (K : X → X → ℝ) (m : X → ℝ) (x : X) : ℝ := ∑ y, K x y * m y

/-- The rate a context reads: the mean of the rates of the contexts like it, weighted by likeness and by
how often each was met. -/
noncomputable def estimate (K : X → X → ℝ) (m p : X → ℝ) (x : X) : ℝ :=
  (∑ y, K x y * m y * p y) / evidence K m x

theorem estimate_sub (K : X → X → ℝ) (m p : X → ℝ) (x : X) (he : evidence K m x ≠ 0) :
    estimate K m p x - p x = (∑ y, K x y * m y * (p y - p x)) / evidence K m x := by
  unfold estimate
  have : ∑ y, K x y * m y * (p y - p x) = ∑ y, K x y * m y * p y - evidence K m x * p x := by
    unfold evidence
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun y _ => by ring
  rw [this]
  field_simp

/-- The error of the estimate is at most the weighted mean of how far the rates of like contexts are
from the rate of this one. -/
theorem estimate_error_le (K : X → X → ℝ) (m p : X → ℝ) (x : X) (hK : ∀ y, 0 ≤ K x y)
    (hm : ∀ y, 0 ≤ m y) (he : 0 < evidence K m x) :
    |estimate K m p x - p x| ≤ (∑ y, K x y * m y * |p y - p x|) / evidence K m x := by
  rw [estimate_sub K m p x he.ne', abs_div, abs_of_pos he]
  refine div_le_div_of_nonneg_right ?_ he.le
  calc |∑ y, K x y * m y * (p y - p x)| ≤ ∑ y, |K x y * m y * (p y - p x)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ = ∑ y, K x y * m y * |p y - p x| := by
        refine Finset.sum_congr rfl fun y _ => ?_
        rw [abs_mul, abs_of_nonneg (mul_nonneg (hK y) (hm y))]

/-- If every context that shares evidence with `x` has a rate within `ε` of that of `x`, so has the
estimate. -/
theorem estimate_error_le_of_alike (K : X → X → ℝ) (m p : X → ℝ) (x : X) (hK : ∀ y, 0 ≤ K x y)
    (hm : ∀ y, 0 ≤ m y) (he : 0 < evidence K m x) (ε : ℝ)
    (h : ∀ y, K x y * m y ≠ 0 → |p y - p x| ≤ ε) :
    |estimate K m p x - p x| ≤ ε := by
  refine (estimate_error_le K m p x hK hm he).trans ?_
  rw [div_le_iff₀ he]
  unfold evidence
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun y _ => ?_
  by_cases z : K x y * m y = 0
  · rw [z]
    simp
  · have := h y z
    have nn : 0 ≤ K x y * m y := mul_nonneg (hK y) (hm y)
    nlinarith

/-- If the contexts that share evidence with `x` all have its rate, the estimate is exact. -/
theorem estimate_exact_of_same (K : X → X → ℝ) (m p : X → ℝ) (x : X) (hK : ∀ y, 0 ≤ K x y)
    (hm : ∀ y, 0 ≤ m y) (he : 0 < evidence K m x) (h : ∀ y, K x y * m y ≠ 0 → p y = p x) :
    estimate K m p x = p x := by
  have := estimate_error_le_of_alike K m p x hK hm he 0 (fun y hy => by rw [h y hy]; simp)
  have := abs_nonneg (estimate K m p x - p x)
  have e : |estimate K m p x - p x| = 0 := le_antisymm ‹_› ‹_›
  linarith [abs_eq_zero.mp e]

/-- The estimate lies between the least and the greatest rate that contributes. -/
theorem estimate_mem_Icc (K : X → X → ℝ) (m p : X → ℝ) (x : X) (hK : ∀ y, 0 ≤ K x y)
    (hm : ∀ y, 0 ≤ m y) (he : 0 < evidence K m x) (lo hi : ℝ)
    (h : ∀ y, K x y * m y ≠ 0 → lo ≤ p y ∧ p y ≤ hi) :
    lo ≤ estimate K m p x ∧ estimate K m p x ≤ hi := by
  unfold estimate
  constructor
  · rw [le_div_iff₀ he]
    unfold evidence
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun y _ => ?_
    by_cases z : K x y * m y = 0
    · rw [z]
      simp
    · have := (h y z).1
      have nn : 0 ≤ K x y * m y := mul_nonneg (hK y) (hm y)
      nlinarith
  · rw [div_le_iff₀ he]
    unfold evidence
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun y _ => ?_
    by_cases z : K x y * m y = 0
    · rw [z]
      simp
    · have := (h y z).2
      have nn : 0 ≤ K x y * m y := mul_nonneg (hK y) (hm y)
      nlinarith

/-! ### Exact contexts, one class, and a family of codes -/

/-- Codes that tell every two contexts apart: likeness is identity. -/
theorem likeness_of_injective [DecidableEq X] (w : H → ℝ) (code : H → X → C)
    (hw : ∑ h, w h = 1) (inj : ∀ h, Function.Injective (code h)) (x y : X) :
    likeness w code x y = if x = y then 1 else 0 := by
  by_cases e : x = y
  · rw [if_pos e, e]
    exact likeness_self w code hw y
  · rw [if_neg e]
    unfold likeness
    refine Finset.sum_eq_zero fun h _ => ?_
    rw [if_neg (fun e' => e (inj h e'))]
    ring

/-- Counting on the exact context: the evidence at a context is how often it was itself met. -/
theorem evidence_exact [DecidableEq X] (m : X → ℝ) (x : X) :
    evidence (fun x y : X => if x = y then (1 : ℝ) else 0) m x = m x := by
  unfold evidence
  dsimp only
  rw [Finset.sum_eq_single x]
  · simp
  · intro y _ hy
    rw [if_neg (fun e => hy e.symm)]
    ring
  · intro hx
    exact absurd (Finset.mem_univ _) hx

/-- So a context never met has no evidence there. -/
theorem evidence_exact_unmet [DecidableEq X] (m : X → ℝ) (x : X) (h : m x = 0) :
    evidence (fun x y : X => if x = y then (1 : ℝ) else 0) m x = 0 := by
  rw [evidence_exact, h]

/-- With a coarse code a context never met has evidence as soon as one context that was met is like
it. -/
theorem evidence_pos_of_like (K : X → X → ℝ) (m : X → ℝ) (x y : X) (hK : ∀ z, 0 ≤ K x z)
    (hm : ∀ z, 0 ≤ m z) (hy : 0 < K x y) (my : 0 < m y) : 0 < evidence K m x := by
  unfold evidence
  calc 0 < K x y * m y := mul_pos hy my
    _ ≤ ∑ z, K x z * m z :=
        Finset.single_le_sum (f := fun z => K x z * m z)
          (fun z _ => mul_nonneg (hK z) (hm z)) (Finset.mem_univ y)

/-! ### Blurring a sign instead of dropping it -/

/-- A context is like itself: under any likeness the evidence is at least how often the context itself
was met. -/
theorem evidence_ge_self (K : X → X → ℝ) (m : X → ℝ) (x : X) (hK : ∀ y, 0 ≤ K x y)
    (hm : ∀ y, 0 ≤ m y) (h1 : K x x = 1) : m x ≤ evidence K m x := by
  unfold evidence
  calc m x = K x x * m x := by rw [h1, one_mul]
    _ ≤ ∑ y, K x y * m y :=
        Finset.single_le_sum (f := fun y => K x y * m y)
          (fun y _ => mul_nonneg (hK y) (hm y)) (Finset.mem_univ x)

/-- A coarser likeness gives more evidence. -/
theorem evidence_mono (K K' : X → X → ℝ) (m : X → ℝ) (x : X) (hm : ∀ y, 0 ≤ m y)
    (h : ∀ y, K x y ≤ K' x y) : evidence K m x ≤ evidence K' m x := by
  unfold evidence
  exact Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_right (h y) (hm y)

/-- A finer likeness is held by the bound of the coarser one: if every context that the coarser
likeness joins to `x` has a rate within `ε`, the estimate under the finer one is within `ε`. -/
theorem estimate_error_le_of_finer (K K' : X → X → ℝ) (m p : X → ℝ) (x : X)
    (hK : ∀ y, 0 ≤ K x y) (hm : ∀ y, 0 ≤ m y) (he : 0 < evidence K m x) (ε : ℝ)
    (finer : ∀ y, K x y ≠ 0 → K' x y ≠ 0) (h : ∀ y, K' x y * m y ≠ 0 → |p y - p x| ≤ ε) :
    |estimate K m p x - p x| ≤ ε := by
  refine estimate_error_le_of_alike K m p x hK hm he ε fun y hy => h y ?_
  exact mul_ne_zero (finer y (left_ne_zero_of_mul hy)) (right_ne_zero_of_mul hy)

/-- A context whose farthest sign is blurred stands between the context without that sign and the
context with it: it has at least the evidence of the longer context and at most that of the shorter.
`K₁` is the likeness of the shorter context, `K₂` that of the blurred sign. -/
theorem blurred_between (K₁ K₂ : X → X → ℝ) (m : X → ℝ) (x : X) (h1 : ∀ y, 0 ≤ K₁ x y)
    (h2 : ∀ y, 0 ≤ K₂ x y) (h2' : ∀ y, K₂ x y ≤ 1) (hm : ∀ y, 0 ≤ m y) (s1 : K₁ x x = 1)
    (s2 : K₂ x x = 1) :
    m x ≤ evidence (fun a b => K₁ a b * K₂ a b) m x
      ∧ evidence (fun a b => K₁ a b * K₂ a b) m x ≤ evidence K₁ m x := by
  constructor
  · exact evidence_ge_self (fun a b => K₁ a b * K₂ a b) m x
      (fun y => mul_nonneg (h1 y) (h2 y)) hm (by simp [s1, s2])
  · exact evidence_mono (fun a b => K₁ a b * K₂ a b) K₁ m x hm
      (fun y => by
        show K₁ x y * K₂ x y ≤ K₁ x y
        nlinarith [h1 y, h2 y, h2' y])

/-- One fixed code, a class: likeness is all or nothing. -/
theorem likeness_single_zero_or_one (code : X → C) (x y : X) :
    likeness (fun _ : Unit => (1 : ℝ)) (fun _ => code) x y = 0
      ∨ likeness (fun _ : Unit => (1 : ℝ)) (fun _ => code) x y = 1 := by
  unfold likeness
  by_cases e : code x = code y
  · right
    simp [e]
  · left
    simp [e]

/-- And it is transitive: classes cannot say that `x` is like `y` and `y` like `z` but `x` not like
`z`. -/
theorem likeness_single_trans (code : X → C) (x y z : X)
    (h1 : likeness (fun _ : Unit => (1 : ℝ)) (fun _ => code) x y = 1)
    (h2 : likeness (fun _ : Unit => (1 : ℝ)) (fun _ => code) y z = 1) :
    likeness (fun _ : Unit => (1 : ℝ)) (fun _ => code) x z = 1 := by
  unfold likeness at *
  by_cases e1 : code x = code y
  · by_cases e2 : code y = code z
    · simp [e1.trans e2]
    · simp [e2] at h2
  · simp [e1] at h1

/-- A family of codes grades likeness: two contexts that some code of positive weight joins and some
code of positive weight parts are neither wholly alike nor wholly unlike. -/
theorem likeness_between (w : H → ℝ) (code : H → X → C) (hw0 : ∀ h, 0 ≤ w h) (hw : ∑ h, w h = 1)
    (x y : X) (hj hp : H) (wj : 0 < w hj) (wp : 0 < w hp) (join : code hj x = code hj y)
    (part : code hp x ≠ code hp y) :
    0 < likeness w code x y ∧ likeness w code x y < 1 := by
  classical
  constructor
  · unfold likeness
    calc 0 < w hj * (if code hj x = code hj y then (1 : ℝ) else 0) := by
          rw [if_pos join]
          linarith
      _ ≤ ∑ h, w h * (if code h x = code h y then (1 : ℝ) else 0) :=
          Finset.single_le_sum
            (f := fun h => w h * (if code h x = code h y then (1 : ℝ) else 0))
            (fun h _ => by
              dsimp only
              split_ifs
              · simpa using hw0 h
              · simp)
            (Finset.mem_univ hj)
  · have key : likeness w code x y + w hp ≤ 1 := by
      unfold likeness
      have e0 : w hp = ∑ h, (if h = hp then w h else 0) := by simp
      rw [e0, ← Finset.sum_add_distrib]
      refine le_trans (b := ∑ h, w h) (Finset.sum_le_sum fun h _ => ?_) hw.le
      by_cases e : h = hp
      · subst e
        rw [if_pos rfl, if_neg part]
        linarith
      · rw [if_neg e]
        split_ifs
        · linarith
        · linarith [hw0 h]
    linarith

end IlmTheory.Alike
