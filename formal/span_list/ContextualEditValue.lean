import Mathlib

/-!
# Value of neighboring glyphs for one optical edit rule

Keep has incremental utility zero. For one fixed rule, `d c` is the signed gain
of editing in context `c`, already multiplied by its nonnegative weight.
Probability weights give expected utility. Common rescaling gives total utility
in the corresponding units. Each context indexes a distinguishable observation.
If several hidden states give the same glyph window, sum their weighted gains
before assigning a gain to that window. Reading costs are excluded.

The oracle knows the true gains. A trained gate has its own decisions, whose
shortfall from the oracle is computed below. No accuracy of a fitted gate is
assumed.
-/

namespace ContextualEditValue
open scoped BigOperators
noncomputable section

variable {C : Type*} [Fintype C]

/-- Total incremental utility, with true selecting edit and false selecting keep. -/
def gain (d : C → ℝ) (edit : C → Bool) : ℝ :=
  ∑ c, if edit c then d c else 0

/-- Keep on ties. Either decision on a true tie has zero regret. -/
def signGate (score : C → ℝ) (c : C) : Bool := decide (0 < score c)

def oracle (d : C → ℝ) : ℝ := ∑ c, max (d c) 0

def bestFixed (d : C → ℝ) : ℝ := max (∑ c, d c) 0

theorem bestFixed_eq_max (d : C → ℝ) :
    bestFixed d = max (gain d (fun _ => true)) (gain d (fun _ => false)) := by
  simp [bestFixed, gain]

/-- Each wrong decision costs exactly the magnitude of its weighted gain. -/
theorem regret_eq_wrong_mass (d : C → ℝ) (edit : C → Bool) :
    oracle d - gain d edit = ∑ c, if edit c = signGate d c then 0 else |d c| := by
  rw [oracle, gain, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro c _
  by_cases h : 0 < d c
  · cases edit c <;> simp [signGate, h, max_eq_left h.le, abs_of_pos h]
  · have hn := le_of_not_gt h
    cases edit c <;> simp [signGate, h, max_eq_right hn, abs_of_nonpos hn]

theorem oracle_attained (d : C → ℝ) : gain d (signGate d) = oracle d := by
  have h := regret_eq_wrong_mass d (signGate d)
  exact (sub_eq_zero.mp (by simpa using h)).symm

theorem gain_le_oracle (d : C → ℝ) (edit : C → Bool) : gain d edit ≤ oracle d := by
  apply sub_nonneg.mp
  rw [regret_eq_wrong_mass]
  exact Finset.sum_nonneg (fun c _ => by split <;> simp)

private theorem max_zero_half (x : ℝ) : max x 0 = (x + |x|) / 2 := by
  rcases le_total 0 x with h | h
  · rw [max_eq_left h, abs_of_nonneg h]
    ring
  · rw [max_eq_right h, abs_of_nonpos h]
    ring

theorem value_eq_abs (d : C → ℝ) :
    oracle d - bestFixed d = ((∑ c, |d c|) - |∑ c, d c|) / 2 := by
  simp only [oracle, bestFixed, max_zero_half, ← Finset.sum_div, Finset.sum_add_distrib]
  ring

/-- The second oracle sum is the total magnitude of losses on harmful edits. -/
theorem value_eq_min (d : C → ℝ) :
    oracle d - bestFixed d = min (oracle d) (oracle (fun c => -d c)) := by
  have net : oracle d - oracle (fun c => -d c) = ∑ c, d c := by
    rw [oracle, oracle, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro c _
    simp only [max_zero_half, abs_neg]
    ring
  rw [bestFixed, ← net]
  simp only [max_def, min_def]
  split_ifs <;> linarith

private theorem oracle_pos_iff (d : C → ℝ) : 0 < oracle d ↔ ∃ c, 0 < d c := by
  constructor
  · intro h
    by_contra! hn
    simp [oracle, fun c => max_eq_right (hn c)] at h
  · rintro ⟨c, hc⟩
    exact Finset.sum_pos' (fun i _ => le_max_right (d i) 0)
      ⟨c, Finset.mem_univ c, lt_of_lt_of_le hc (le_max_left _ _)⟩

theorem value_pos_iff (d : C → ℝ) :
    0 < oracle d - bestFixed d ↔ (∃ c, 0 < d c) ∧ (∃ c, d c < 0) := by
  rw [value_eq_min, lt_min_iff, oracle_pos_iff, oracle_pos_iff]
  simp

/-- The available oracle improvement is the exact budget for a fitted gate's mistakes. -/
theorem beats_fixed_iff (d : C → ℝ) (edit : C → Bool) :
    bestFixed d < gain d edit ↔
      (∑ c, if edit c = signGate d c then 0 else |d c|) < oracle d - bestFixed d := by
  rw [← regret_eq_wrong_mass]
  constructor <;> intro h <;> linarith

/-- The sign gate's loss is bounded by absolute estimation error with constant one. -/
theorem estimated_regret_le (d estimate : C → ℝ) :
    oracle d - gain d (signGate estimate) ≤ ∑ c, |d c - estimate c| := by
  rw [regret_eq_wrong_mass]
  apply Finset.sum_le_sum
  intro c _
  by_cases hd : 0 < d c <;> by_cases he : 0 < estimate c
  · simp [signGate, hd, he]
  · simp [signGate, hd, he, abs_of_pos hd]
    linarith [le_abs_self (d c - estimate c)]
  · simp [signGate, hd, he, abs_of_nonpos (le_of_not_gt hd)]
    linarith [neg_abs_le (d c - estimate c)]
  · simp [signGate, hd, he]

/-- A sufficient condition for the estimated gate to improve on both fixed choices. -/
theorem estimated_beats_fixed (d estimate : C → ℝ)
    (h : (∑ c, |d c - estimate c|) < oracle d - bestFixed d) :
    bestFixed d < gain d (signGate estimate) := by
  linarith [estimated_regret_le d estimate]

#print axioms bestFixed_eq_max
#print axioms regret_eq_wrong_mass
#print axioms oracle_attained
#print axioms gain_le_oracle
#print axioms value_eq_abs
#print axioms value_eq_min
#print axioms value_pos_iff
#print axioms beats_fixed_iff
#print axioms estimated_regret_le
#print axioms estimated_beats_fixed

end
end ContextualEditValue
