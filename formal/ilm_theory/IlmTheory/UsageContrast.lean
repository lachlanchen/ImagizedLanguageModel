import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Two independent usage queries on the same candidate page

The attached definition is A at x and B at y. Entries are finite, real
log-likelihoods per event, including the end event. The same head-only
scores and the same candidate-order tie break apply to both queries.
-/
namespace IlmTheory.UsageContrast

structure Scores where
  xA : ℝ
  xB : ℝ
  yA : ℝ
  yB : ℝ

noncomputable def discrimination (s : Scores) : ℝ :=
  ((s.xA - s.yA) + (s.yB - s.xB)) / 2

def adjusted (s : Scores) (a b : ℝ) : Scores :=
  ⟨s.xA - a, s.xB - b, s.yA - a, s.yB - b⟩

theorem head_terms_cancel (s : Scores) (a b : ℝ) :
    discrimination (adjusted s a b) = discrimination s := by
  unfold discrimination adjusted
  dsimp
  ring

theorem discrimination_eq_mean_margins (s : Scores) :
    discrimination s = ((s.xA - s.xB) + (s.yB - s.yA)) / 2 := by
  unfold discrimination
  ring

/-- A is offered first exactly when a tied comparison selects A. -/
def bothCorrect (s : Scores) (aFirst : Bool) : Prop :=
  if aFirst then s.xB ≤ s.xA ∧ s.yA < s.yB
  else s.xB < s.xA ∧ s.yA ≤ s.yB

theorem both_implies_positive (s : Scores) (aFirst : Bool) (h : bothCorrect s aFirst) :
    0 < discrimination s := by
  cases aFirst <;> simp [bothCorrect] at h <;> unfold discrimination <;> linarith [h.1, h.2]

theorem calibrated_both_implies_raw_positive (s : Scores) (a b : ℝ) (order : Bool)
    (h : bothCorrect (adjusted s a b) order) : 0 < discrimination s := by
  rw [← head_terms_cancel s a b]
  exact both_implies_positive _ _ h

theorem head_only_contrast_zero (a b : ℝ) :
    discrimination ⟨a, b, a, b⟩ = 0 := by simp [discrimination]

/-- All four log scores are negative. Both independent choices favor A. -/
theorem positive_is_insufficient :
    ∃ s : Scores, discrimination s = 3 / 4 ∧ ∀ order, ¬ bothCorrect s order := by
  refine ⟨⟨-1, -4, -3 / 2, -3⟩, ?_, ?_⟩
  · norm_num [discrimination]
  · intro order
    cases order <;> norm_num [bothCorrect]

end IlmTheory.UsageContrast
