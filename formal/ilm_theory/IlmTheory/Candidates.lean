/-
  What a short list of candidates says at a question.

  A part scores a few candidate signs and keeps the rest of its mass for "another sign". Laid on the signs as the
  learner lays its own mass, that rest completes the part to a distribution over all signs: it charges a candidate
  at most what the part charges it, and any sign at most what the learner charges it plus the price of the mass
  the part kept back. At a question of the learner's tree the completed part answers with a weighted mean of two
  answers, the candidates' own (their mass on the yes side over their mass below the question) and the learner's,
  weighted by the candidates' mass below the question and by what the part holds for another sign that has come
  this far. Where no candidate lies below the question it says what the learner says; where the learner thinks the
  path unlikely and the candidates lie there, it says what the candidates say.
-/
import Mathlib
import IlmTheory.Overlap

namespace IlmTheory.Candidates

open Finset BigOperators
open IlmTheory.Overlap (mass)

set_option linter.unusedSectionVars false

variable {Y : Type*} [DecidableEq Y]

/-- The part completed by the learner: the part's mass on a sign (zero unless it is a candidate), and what the
part holds for another sign laid on the signs as the learner lays its mass. -/
def completed (c : Y → ℝ) (o : ℝ) (p : Y → ℝ) (y : Y) : ℝ := c y + o * p y

/-- Its mass on a set of signs. -/
theorem completed_mass (c : Y → ℝ) (o : ℝ) (p : Y → ℝ) (L : Finset Y) :
    mass (completed c o p) L = mass c L + o * mass p L := by
  unfold mass completed
  rw [Finset.sum_add_distrib, Finset.mul_sum]

/-- The completed part is a distribution over the signs. -/
theorem completed_sum [Fintype Y] (c : Y → ℝ) (o : ℝ) (p : Y → ℝ) (hp : ∑ y, p y = 1)
    (hc : ∑ y, c y + o = 1) : ∑ y, completed c o p y = 1 := by
  unfold completed
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hp, mul_one, hc]

theorem completed_nonneg (c : Y → ℝ) (o : ℝ) (p : Y → ℝ) (hc : ∀ y, 0 ≤ c y) (ho : 0 ≤ o)
    (hp : ∀ y, 0 ≤ p y) (y : Y) : 0 ≤ completed c o p y :=
  add_nonneg (hc y) (mul_nonneg ho (hp y))

/-- A candidate costs the completed part at most what it costs the part. -/
theorem loss_le_candidate (c : Y → ℝ) (o : ℝ) (p : Y → ℝ) (ho : 0 ≤ o) (hp : ∀ y, 0 ≤ p y) (y : Y)
    (hcy : 0 < c y) : -Real.log (completed c o p y) ≤ -Real.log (c y) := by
  have h : c y ≤ completed c o p y := by
    unfold completed
    have := mul_nonneg ho (hp y)
    linarith
  have := Real.log_le_log hcy h
  linarith

/-- Any sign costs the completed part at most what it costs the learner, and the price of the mass kept back. -/
theorem loss_le_learner (c : Y → ℝ) (o : ℝ) (p : Y → ℝ) (hc : ∀ y, 0 ≤ c y) (ho : 0 < o) (y : Y)
    (hpy : 0 < p y) : -Real.log (completed c o p y) ≤ -Real.log (p y) + -Real.log o := by
  have h : o * p y ≤ completed c o p y := by
    unfold completed
    have := hc y
    linarith
  have hpos : 0 < o * p y := mul_pos ho hpy
  have := Real.log_le_log hpos h
  rw [Real.log_mul ho.ne' hpy.ne'] at this
  linarith

/-- A sign that is no candidate costs exactly the learner's price and the price of the mass kept back. -/
theorem loss_of_other (c : Y → ℝ) (o : ℝ) (p : Y → ℝ) (ho : 0 < o) (y : Y) (hpy : 0 < p y)
    (hcy : c y = 0) : -Real.log (completed c o p y) = -Real.log (p y) + -Real.log o := by
  unfold completed
  rw [hcy, zero_add, Real.log_mul ho.ne' hpy.ne']
  ring

/-- What the part says at a question: `my` and `mn` are its candidates' mass on the yes side and on the no side,
`w` is what it holds for another sign that has come this far, and `b` is the answer given to that. -/
noncomputable def view (my mn w b : ℝ) : ℝ := (my + w * b) / (my + mn + w)

/-- The answer of the completed part at a fork is this view, with the learner's mass below the fork for the weight
and the learner's own answer for `b`. -/
theorem completed_answer (c : Y → ℝ) (o : ℝ) (p : Y → ℝ) (L R : Finset Y) (h : mass p L + mass p R ≠ 0) :
    mass (completed c o p) L / (mass (completed c o p) L + mass (completed c o p) R)
      = view (mass c L) (mass c R) (o * (mass p L + mass p R)) (mass p L / (mass p L + mass p R)) := by
  rw [completed_mass, completed_mass]
  unfold view
  have e : o * (mass p L + mass p R) * (mass p L / (mass p L + mass p R)) = o * mass p L := by
    field_simp
    ring
  rw [e]
  congr 1
  ring

/-- The view is a weighted mean of the candidates' own answer and the answer given to another sign. -/
theorem view_eq_weighted (my mn w b : ℝ) (hm : my + mn ≠ 0) (hs : my + mn + w ≠ 0) :
    view my mn w b = (my + mn) / (my + mn + w) * (my / (my + mn)) + w / (my + mn + w) * b := by
  unfold view
  field_simp
  ring

/-- How far the view stands from the candidates' answer. -/
theorem view_sub_candidates (my mn w b : ℝ) (hm : my + mn ≠ 0) (hs : my + mn + w ≠ 0) :
    view my mn w b - my / (my + mn) = w / (my + mn + w) * (b - my / (my + mn)) := by
  unfold view
  field_simp
  ring

/-- How far the view stands from the other answer. -/
theorem view_sub_other (my mn w b : ℝ) (hm : my + mn ≠ 0) (hs : my + mn + w ≠ 0) :
    view my mn w b - b = (my + mn) / (my + mn + w) * (my / (my + mn) - b) := by
  unfold view
  field_simp
  ring

/-- The view lies between the two answers (the candidates' answer below). -/
theorem view_between (my mn w b : ℝ) (hm : 0 < my + mn) (hw : 0 ≤ w) (hab : my / (my + mn) ≤ b) :
    my / (my + mn) ≤ view my mn w b ∧ view my mn w b ≤ b := by
  have hs : 0 < my + mn + w := by linarith
  constructor
  · have h := view_sub_candidates my mn w b hm.ne' hs.ne'
    have h2 : 0 ≤ w / (my + mn + w) * (b - my / (my + mn)) :=
      mul_nonneg (div_nonneg hw hs.le) (by linarith)
    linarith
  · have h := view_sub_other my mn w b hm.ne' hs.ne'
    have h2 : (my + mn) / (my + mn + w) * (my / (my + mn) - b) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (div_nonneg hm.le hs.le) (by linarith)
    linarith

/-- The view lies between the two answers (the candidates' answer above). -/
theorem view_between' (my mn w b : ℝ) (hm : 0 < my + mn) (hw : 0 ≤ w) (hab : b ≤ my / (my + mn)) :
    b ≤ view my mn w b ∧ view my mn w b ≤ my / (my + mn) := by
  have hs : 0 < my + mn + w := by linarith
  constructor
  · have h := view_sub_other my mn w b hm.ne' hs.ne'
    have h2 : 0 ≤ (my + mn) / (my + mn + w) * (my / (my + mn) - b) :=
      mul_nonneg (div_nonneg hm.le hs.le) (by linarith)
    linarith
  · have h := view_sub_candidates my mn w b hm.ne' hs.ne'
    have h2 : w / (my + mn + w) * (b - my / (my + mn)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (div_nonneg hw hs.le) (by linarith)
    linarith

/-- Where no candidate lies below the question the view says what is said for another sign: nothing new. -/
theorem view_of_no_candidate (w b : ℝ) (hw : w ≠ 0) : view 0 0 w b = b := by
  unfold view
  field_simp

/-- Where nothing is held for another sign the view is the candidates' answer. -/
theorem view_of_no_other (my mn b : ℝ) : view my mn 0 b = my / (my + mn) := by
  unfold view
  simp

/-- The view is an answer: above zero. -/
theorem view_pos (my mn w b : ℝ) (hmy : 0 ≤ my) (hmn : 0 ≤ mn) (hw : 0 < w) (hb : 0 < b) :
    0 < view my mn w b := by
  unfold view
  have := mul_pos hw hb
  exact div_pos (by linarith) (by linarith)

/-- The view is an answer: below one. -/
theorem view_lt_one (my mn w b : ℝ) (hmy : 0 ≤ my) (hmn : 0 ≤ mn) (hw : 0 < w) (hb : b < 1) :
    view my mn w b < 1 := by
  unfold view
  rw [div_lt_one (by linarith)]
  nlinarith

/-- The weight of the candidates' answer falls as more is held for another sign at this question, and rises
toward one as that falls: deep on a path the learner thinks unlikely, the candidates that lie there decide. -/
theorem candidates_weight_antitone (m w w' : ℝ) (hm : 0 < m) (hw : 0 ≤ w) (hww : w ≤ w') :
    m / (m + w') ≤ m / (m + w) := by
  rw [div_le_div_iff (by linarith) (by linarith)]
  nlinarith

/-- The view is within the weight of the other answer of the candidates' answer. -/
theorem view_near_candidates (my mn w b : ℝ) (hm : 0 < my + mn) (hw : 0 ≤ w) (hb0 : 0 ≤ b) (hb1 : b ≤ 1)
    (hmy : 0 ≤ my) (hmn : 0 ≤ mn) :
    |view my mn w b - my / (my + mn)| ≤ w / (my + mn + w) := by
  have hs : 0 < my + mn + w := by linarith
  rw [view_sub_candidates my mn w b hm.ne' hs.ne', abs_mul, abs_of_nonneg (div_nonneg hw hs.le)]
  have ha0 : 0 ≤ my / (my + mn) := div_nonneg hmy hm.le
  have ha1 : my / (my + mn) ≤ 1 := by
    rw [div_le_one hm]
    linarith
  have h : |b - my / (my + mn)| ≤ 1 := by
    rw [abs_le]
    constructor <;> linarith
  calc w / (my + mn + w) * |b - my / (my + mn)| ≤ w / (my + mn + w) * 1 :=
        mul_le_mul_of_nonneg_left h (div_nonneg hw hs.le)
    _ = w / (my + mn + w) := mul_one _

/-- A short list is enough for its own signs. Against the product formed over all the signs, the product formed
over the candidates gives each candidate at least the first expert's mass on the list times as much. -/
theorem short_list_keeps [Fintype Y] (p e : Y → ℝ) (K : Finset Y) (hp : ∀ y, 0 ≤ p y) (he : ∀ y, 0 ≤ e y)
    (hK : 0 < mass (fun z => p z * e z) K) (y : Y) (hy : y ∈ K) :
    mass p K * (p y * e y / ∑ z, p z * e z) ≤ Overlap.overCandidates p e K y := by
  have hall : mass (fun z => p z * e z) K ≤ ∑ z, p z * e z := by
    unfold mass
    exact Finset.sum_le_univ_sum_of_nonneg (fun z => mul_nonneg (hp z) (he z))
  have hpos : 0 < ∑ z, p z * e z := lt_of_lt_of_le hK hall
  have hpK : 0 ≤ mass p K := Finset.sum_nonneg (fun z _ => hp z)
  have hnum : 0 ≤ p y * e y := mul_nonneg (hp y) (he y)
  have h1 : p y * e y / ∑ z, p z * e z ≤ p y * e y / mass (fun z => p z * e z) K := by
    rw [div_le_div_iff hpos hK]
    exact mul_le_mul_of_nonneg_left hall hnum
  simp only [Overlap.overCandidates, hy, if_true]
  calc mass p K * (p y * e y / ∑ z, p z * e z)
      ≤ mass p K * (p y * e y / mass (fun z => p z * e z) K) := mul_le_mul_of_nonneg_left h1 hpK
    _ = p y * e y * (mass p K / mass (fun z => p z * e z) K) := by ring

/-- In code length: a candidate costs the short list at most what it costs the product over all the signs, and
the price of the mass the first expert leaves outside the list. -/
theorem short_list_loss [Fintype Y] (p e : Y → ℝ) (K : Finset Y) (hp : ∀ y, 0 ≤ p y) (he : ∀ y, 0 ≤ e y)
    (hK : 0 < mass (fun z => p z * e z) K) (hpK : 0 < mass p K) (y : Y) (hy : y ∈ K) (hpy : 0 < p y * e y) :
    -Real.log (Overlap.overCandidates p e K y)
      ≤ -Real.log (p y * e y / ∑ z, p z * e z) + -Real.log (mass p K) := by
  have h := short_list_keeps p e K hp he hK y hy
  have hall : mass (fun z => p z * e z) K ≤ ∑ z, p z * e z := by
    unfold mass
    exact Finset.sum_le_univ_sum_of_nonneg (fun z => mul_nonneg (hp z) (he z))
  have hpos : 0 < ∑ z, p z * e z := lt_of_lt_of_le hK hall
  have hr : 0 < p y * e y / ∑ z, p z * e z := div_pos hpy hpos
  have hl : 0 < mass p K * (p y * e y / ∑ z, p z * e z) := mul_pos hpK hr
  have h2 := Real.log_le_log hl h
  rw [Real.log_mul hpK.ne' hr.ne'] at h2
  linarith

/-- A sign outside the list is left as the first expert has it: what the second expert says of it is lost. -/
theorem short_list_outside (p e : Y → ℝ) (K : Finset Y) (y : Y) (hy : y ∉ K) :
    Overlap.overCandidates p e K y = p y := by
  simp [Overlap.overCandidates, hy]

end IlmTheory.Candidates
