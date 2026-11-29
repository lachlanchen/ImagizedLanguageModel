import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Finite information theory for a visual reader

Everything is over finite types with real masses. We avoid Mathlib's junk
value `Real.log 0 = 0` by always assuming that the predictor is positive
wherever the true distribution is positive (`0 < p i → 0 < q i`). Under that
hypothesis every quantity below is the textbook one.

* `gibbs` : relative entropy is nonnegative (sub-probability `q` allowed).
* `gibbs_strict`, `kl_eq_zero_support` : equality forces agreement on the support.
* `crossEntropy_eq` : log-loss of `q` = entropy of `p` + KL(p‖q).
* `excessRisk_eq_kl`, `excessRisk_nonneg` : H(Y|φX) − H(Y|X) is a KL divergence,
  i.e. the conditional mutual information I(Y;X|φX) ≥ 0.
* `sufficient_no_excess` and `injective_no_excess` : a sufficient (in particular
  an injective, e.g. lossless rendering) representation loses nothing.
* `zero_excess_sufficient` : zero excess risk forces sufficiency on the support.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

variable {ι : Type*} [Fintype ι]

/-- Relative entropy `∑ p log (p/q)` (natural units). -/
noncomputable def kl (p q : ι → ℝ) : ℝ := ∑ i, p i * Real.log (p i / q i)

/-- Expected log-loss of predictor `q` under truth `p`. -/
noncomputable def crossEntropy (p q : ι → ℝ) : ℝ := ∑ i, p i * (-Real.log (q i))

/-- Shannon entropy. -/
noncomputable def entropy (p : ι → ℝ) : ℝ := crossEntropy p p

/-- One term of the Gibbs argument: `p - q ≤ p log (p/q)`. -/
lemma gibbs_term {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hs : 0 < a → 0 < b) :
    a - b ≤ a * Real.log (a / b) := by
  rcases ha.lt_or_eq with ha' | ha'
  · have hb' := hs ha'
    have hlog : Real.log (b / a) ≤ b / a - 1 := Real.log_le_sub_one_of_pos (div_pos hb' ha')
    have hflip : Real.log (a / b) = -Real.log (b / a) := by
      rw [← Real.log_inv, inv_div]
    have hmul : a * Real.log (b / a) ≤ a * (b / a - 1) := mul_le_mul_of_nonneg_left hlog ha
    have heq : a * (b / a - 1) = b - a := by field_simp
    rw [hflip]; linarith
  · subst ha'; simp; exact hb

/-- Strict version of `gibbs_term` when the two masses differ on the support. -/
lemma gibbs_term_strict {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hne : b ≠ a) :
    a - b < a * Real.log (a / b) := by
  have hne' : b / a ≠ 1 := by
    intro h; apply hne; field_simp at h; linarith
  have hlog : Real.log (b / a) < b / a - 1 := Real.log_lt_sub_one_of_pos (div_pos hb ha) hne'
  have hflip : Real.log (a / b) = -Real.log (b / a) := by
    rw [← Real.log_inv, inv_div]
  have hmul : a * Real.log (b / a) < a * (b / a - 1) := mul_lt_mul_of_pos_left hlog ha
  have heq : a * (b / a - 1) = b - a := by field_simp
  rw [hflip]; linarith

/-- **Gibbs inequality.** `q` may be a sub-probability (`∑ q ≤ 1`). -/
theorem gibbs (p q : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hs : ∀ i, 0 < p i → 0 < q i) (hp1 : ∑ i, p i = 1) (hq1 : ∑ i, q i ≤ 1) :
    0 ≤ kl p q := by
  have h : ∑ i, (p i - q i) ≤ kl p q :=
    Finset.sum_le_sum fun i _ => gibbs_term (hp i) (hq i) (hs i)
  rw [Finset.sum_sub_distrib, hp1] at h
  linarith

/-- Strict Gibbs: any disagreement on the support of `p` makes KL positive. -/
theorem gibbs_strict (p q : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hs : ∀ i, 0 < p i → 0 < q i) (hp1 : ∑ i, p i = 1) (hq1 : ∑ i, q i ≤ 1)
    (j : ι) (hj : 0 < p j) (hne : q j ≠ p j) : 0 < kl p q := by
  have h : ∑ i, (p i - q i) < kl p q :=
    Finset.sum_lt_sum (fun i _ => gibbs_term (hp i) (hq i) (hs i))
      ⟨j, Finset.mem_univ _, gibbs_term_strict hj (hs j hj) hne⟩
  rw [Finset.sum_sub_distrib, hp1] at h
  linarith

theorem kl_eq_zero_support (p q : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hs : ∀ i, 0 < p i → 0 < q i) (hp1 : ∑ i, p i = 1) (hq1 : ∑ i, q i ≤ 1)
    (h0 : kl p q = 0) : ∀ i, 0 < p i → q i = p i := by
  intro j hj
  by_contra hne
  have := gibbs_strict p q hp hq hs hp1 hq1 j hj hne
  linarith

/-- **Log-loss decomposition.** Expected log-loss = entropy + KL. -/
theorem crossEntropy_eq (p q : ι → ℝ) (hs : ∀ i, 0 < p i → 0 < q i)
    (hp : ∀ i, 0 ≤ p i) :
    crossEntropy p q = entropy p + kl p q := by
  unfold entropy crossEntropy kl
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rcases (hp i).lt_or_eq with h | h
  · rw [Real.log_div h.ne' (hs i h).ne']; ring
  · rw [← h]; simp

/-- The Bayes predictor is optimal under log-loss. -/
theorem crossEntropy_ge_entropy (p q : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hs : ∀ i, 0 < p i → 0 < q i) (hp1 : ∑ i, p i = 1) (hq1 : ∑ i, q i ≤ 1) :
    entropy p ≤ crossEntropy p q := by
  rw [crossEntropy_eq p q hs hp]
  linarith [gibbs p q hp hq hs hp1 hq1]

/-- **Accuracy from entropy.** The most likely answer has probability at least
`exp (−H)`: `−log (max p) ≤ H(p)`. Averaging over contexts (Jensen) the Bayes
top-1 accuracy is at least `exp (−H(Y | X))`, which links the exact-match
counts reported by the experiments to the log-loss theory. -/
theorem neg_log_max_le_entropy (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1)
    (j : ι) (hmax : ∀ i, p i ≤ p j) : -Real.log (p j) ≤ entropy p := by
  unfold entropy crossEntropy
  calc -Real.log (p j) = ∑ i, p i * (-Real.log (p j)) := by rw [← Finset.sum_mul, hp1, one_mul]
    _ ≤ ∑ i, p i * (-Real.log (p i)) := by
      refine Finset.sum_le_sum fun i _ => ?_
      rcases (hp i).lt_or_eq with h | h
      · exact mul_le_mul_of_nonneg_left (neg_le_neg (Real.log_le_log h (hmax i))) h.le
      · rw [← h]; simp

/-- **Meaning loss versus reference loss.** If every element of an acceptable
set `A` of written realisations conveys the requested meaning, the meaning
log-loss `−log q(A)` never exceeds the log-loss of any single reference in `A`.
Exact-reference training and exact-match scoring therefore penalise valid
paraphrases by `−log q(y | A)`; they bound, but do not measure, meaning. -/
theorem set_logloss_le (q : ι → ℝ) (hq : ∀ i, 0 ≤ q i) (A : Finset ι) (y : ι) (hy : y ∈ A)
    (hqy : 0 < q y) : -Real.log (∑ i in A, q i) ≤ -Real.log (q y) :=
  neg_le_neg (Real.log_le_log hqy (Finset.single_le_sum (fun i _ => hq i) hy))

/-! ## Representations: what the reader must keep -/

section Representation

variable {X Y R : Type*} [Fintype X] [Fintype Y] [Fintype R] [DecidableEq R]

/-- Marginal of the source page-and-question `x`. -/
def px (P : X → Y → ℝ) (x : X) : ℝ := ∑ y, P x y

/-- Joint mass of representation value `r` and answer `y`. -/
def pRY (P : X → Y → ℝ) (φ : X → R) (r : R) (y : Y) : ℝ :=
  ∑ x in univ.filter (fun x => φ x = r), P x y

def pR (P : X → Y → ℝ) (φ : X → R) (r : R) : ℝ := ∑ y, pRY P φ r y

/-- Bayes predictor from the full source. -/
noncomputable def condX (P : X → Y → ℝ) (x : X) (y : Y) : ℝ := P x y / px P x

/-- Bayes predictor from the representation only. -/
noncomputable def condR (P : X → Y → ℝ) (φ : X → R) (r : R) (y : Y) : ℝ :=
  pRY P φ r y / pR P φ r

/-- H(Y | X). -/
noncomputable def condEntX (P : X → Y → ℝ) : ℝ :=
  ∑ x, ∑ y, P x y * (-Real.log (condX P x y))

/-- H(Y | φ X): the best achievable log-loss from the representation. -/
noncomputable def condEntR (P : X → Y → ℝ) (φ : X → R) : ℝ :=
  ∑ x, ∑ y, P x y * (-Real.log (condR P φ (φ x) y))

/-- The comparison distribution `p(x) p(y | φ x)` on pairs. -/
noncomputable def proxy (P : X → Y → ℝ) (φ : X → R) (xy : X × Y) : ℝ :=
  px P xy.1 * condR P φ (φ xy.1) xy.2

variable (P : X → Y → ℝ) (φ : X → R)

lemma le_px (hP : ∀ x y, 0 ≤ P x y) (x : X) (y : Y) : P x y ≤ px P x :=
  Finset.single_le_sum (fun y _ => hP x y) (Finset.mem_univ y)

lemma le_pRY (hP : ∀ x y, 0 ≤ P x y) (x : X) (y : Y) : P x y ≤ pRY P φ (φ x) y :=
  Finset.single_le_sum (f := fun x' => P x' y) (fun x' _ => hP x' y)
    (by simp : x ∈ univ.filter (fun x' => φ x' = φ x))

lemma pRY_nonneg (hP : ∀ x y, 0 ≤ P x y) (r : R) (y : Y) : 0 ≤ pRY P φ r y :=
  Finset.sum_nonneg fun x _ => hP x y

lemma le_pR (hP : ∀ x y, 0 ≤ P x y) (r : R) (y : Y) : pRY P φ r y ≤ pR P φ r :=
  Finset.single_le_sum (fun y _ => pRY_nonneg P φ hP r y) (Finset.mem_univ y)

lemma condR_nonneg (hP : ∀ x y, 0 ≤ P x y) (r : R) (y : Y) : 0 ≤ condR P φ r y :=
  div_nonneg (pRY_nonneg P φ hP r y) (Finset.sum_nonneg fun y _ => pRY_nonneg P φ hP r y)

lemma condR_pos (hP : ∀ x y, 0 ≤ P x y) (x : X) (y : Y) (h : 0 < P x y) :
    0 < condR P φ (φ x) y := by
  have h1 := lt_of_lt_of_le h (le_pRY P φ hP x y)
  exact div_pos h1 (lt_of_lt_of_le h1 (le_pR P φ hP _ y))

lemma sum_condR_le (hP : ∀ x y, 0 ≤ P x y) (r : R) : ∑ y, condR P φ r y ≤ 1 := by
  unfold condR
  rw [← Finset.sum_div]
  have h0 : 0 ≤ ∑ y, pRY P φ r y := Finset.sum_nonneg fun y _ => pRY_nonneg P φ hP r y
  change (∑ y, pRY P φ r y) / (∑ y, pRY P φ r y) ≤ 1
  rcases h0.lt_or_eq with h | h
  · rw [div_self h.ne']
  · rw [← h]; simp

lemma sum_px (P : X → Y → ℝ) : ∑ x, px P x = ∑ xy : X × Y, P xy.1 xy.2 := by
  unfold px; rw [Fintype.sum_prod_type]

lemma proxy_sum_le (hP : ∀ x y, 0 ≤ P x y) (hP1 : ∑ xy : X × Y, P xy.1 xy.2 = 1) :
    ∑ xy, proxy P φ xy ≤ 1 := by
  unfold proxy
  rw [Fintype.sum_prod_type]
  have : ∀ x, ∑ y, px P x * condR P φ (φ x) y ≤ px P x := by
    intro x
    rw [← Finset.mul_sum]
    have h0 : 0 ≤ px P x := Finset.sum_nonneg fun y _ => hP x y
    calc px P x * ∑ y, condR P φ (φ x) y ≤ px P x * 1 :=
          mul_le_mul_of_nonneg_left (sum_condR_le P φ hP _) h0
      _ = px P x := mul_one _
  calc ∑ x, ∑ y, px P x * condR P φ (φ x) y ≤ ∑ x, px P x := Finset.sum_le_sum fun x _ => this x
    _ = 1 := by rw [sum_px, hP1]

/-- **Excess risk of a representation is a KL divergence**:
`H(Y|φX) − H(Y|X) = KL(p(x,y) ‖ p(x) p(y|φx)) = I(Y ; X | φX)`. -/
theorem excessRisk_eq_kl (hP : ∀ x y, 0 ≤ P x y) :
    condEntR P φ - condEntX P = kl (fun xy : X × Y => P xy.1 xy.2) (proxy P φ) := by
  unfold condEntR condEntX kl proxy
  rw [Fintype.sum_prod_type, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun y _ => ?_
  rcases (hP x y).lt_or_eq with h | h
  · have hx : 0 < px P x := lt_of_lt_of_le h (le_px P hP x y)
    have hr : 0 < condR P φ (φ x) y := condR_pos P φ hP x y h
    unfold condX
    rw [Real.log_div h.ne' (mul_pos hx hr).ne', Real.log_mul hx.ne' hr.ne',
      Real.log_div h.ne' hx.ne']
    ring
  · have h' : P x y = 0 := h.symm
    simp [h']

/-- **Data-processing for readers**: no representation beats the source. -/
theorem excessRisk_nonneg (hP : ∀ x y, 0 ≤ P x y) (hP1 : ∑ xy : X × Y, P xy.1 xy.2 = 1) :
    condEntX P ≤ condEntR P φ := by
  have h := excessRisk_eq_kl P φ hP
  have hk : 0 ≤ kl (fun xy : X × Y => P xy.1 xy.2) (proxy P φ) := by
    apply gibbs
    · intro xy; exact hP _ _
    · intro xy; exact mul_nonneg (Finset.sum_nonneg fun y _ => hP _ y) (condR_nonneg P φ hP _ _)
    · intro xy hxy
      exact mul_pos (lt_of_lt_of_le hxy (le_px P hP _ _)) (condR_pos P φ hP _ _ hxy)
    · exact hP1
    · exact proxy_sum_le P φ hP hP1
  linarith

/-- **Sufficiency**: if the representation's Bayes predictor agrees with the
source's wherever the source has mass, nothing is lost. -/
theorem sufficient_no_excess (hP : ∀ x y, 0 ≤ P x y)
    (hsuff : ∀ x y, 0 < P x y → condX P x y = condR P φ (φ x) y) :
    condEntR P φ = condEntX P := by
  unfold condEntR condEntX
  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
  rcases (hP x y).lt_or_eq with h | h
  · rw [hsuff x y h]
  · rw [← h]; simp

/-- **Zero excess risk forces sufficiency on the support** (the converse). -/
theorem zero_excess_sufficient (hP : ∀ x y, 0 ≤ P x y)
    (hP1 : ∑ xy : X × Y, P xy.1 xy.2 = 1) (h0 : condEntR P φ = condEntX P) :
    ∀ x y, 0 < P x y → condR P φ (φ x) y = condX P x y := by
  intro x y hxy
  have hk : kl (fun xy : X × Y => P xy.1 xy.2) (proxy P φ) = 0 := by
    rw [← excessRisk_eq_kl P φ hP, h0, sub_self]
  have hq := kl_eq_zero_support (fun xy : X × Y => P xy.1 xy.2) (proxy P φ)
    (fun xy => hP _ _)
    (fun xy => mul_nonneg (Finset.sum_nonneg fun y _ => hP _ y) (condR_nonneg P φ hP _ _))
    (fun xy hxy => mul_pos (lt_of_lt_of_le hxy (le_px P hP _ _)) (condR_pos P φ hP _ _ hxy))
    hP1 (proxy_sum_le P φ hP hP1) hk (x, y) hxy
  have hx : 0 < px P x := lt_of_lt_of_le hxy (le_px P hP x y)
  unfold proxy at hq
  simp only at hq
  unfold condX
  field_simp
  linarith [hq]

/-- An injective representation (for example rendering clean text into
print, when the text can be read back exactly) is sufficient. Consequently a
pixel input carries **no more** information about the answer than the text it
was rendered from: any efficiency advantage of a visual reader on clean print
must come from computation or inductive bias, not from information. -/
theorem injective_no_excess (hP : ∀ x y, 0 ≤ P x y) (hφ : Function.Injective φ) :
    condEntR P φ = condEntX P := by
  apply sufficient_no_excess P φ hP
  intro x y _
  have hfilt : univ.filter (fun x' => φ x' = φ x) = {x} := by
    ext x'; simp [hφ.eq_iff]
  unfold condX condR pR pRY px
  simp only [hfilt, Finset.sum_singleton]

end Representation

end IlmTheory
