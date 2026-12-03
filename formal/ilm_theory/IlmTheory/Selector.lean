import Mathlib

/-!
# Choosing between two writers from the source alone

Two writers answer the same page. A baseline's answer is kept unless a selector, which
sees the source and not the answer's correctness, switches to the alternative's.
For page `i`: weight `w i`, switch `s i`, `a i` whether the alternative's answer is
faithful, `b i` whether the baseline's is (both may be, by different surfaces; neither may be).

* what the selector gains is what it recovers less what it harms, and nothing else;
* from a feature of the source the best selector switches where the alternative's
  exclusive successes outweigh the baseline's, and it beats the better fixed writer
  exactly when the feature has a reversal;
* labels flipped at a rate below one half shrink a measured gain and do not turn it;
  missing labels and forced preferences on pages where both or neither succeed
  bound it from both sides by their mass;
* exact agreement with one reference leaves the gain undetermined by the mass of
  switched pages whose answers do not match, and both ends are attained;
* a rule that loosens its threshold only while each step passes its own test
  takes a bad step only if that step passed.
-/

namespace IlmTheory.Selector

open Finset
open scoped BigOperators

variable {I : Type*} [Fintype I]

/-- What the selector's answers gain over the baseline's. -/
def gain (w s a b : I → ℝ) : ℝ := ∑ i, w i * s i * (a i - b i)

/-- Recovered: switched where the alternative is faithful and the baseline is not. -/
def rescue (w s a b : I → ℝ) : ℝ := ∑ i, w i * s i * (a i * (1 - b i))

/-- Harmed: switched where the baseline is faithful and the alternative is not. -/
def harm (w s a b : I → ℝ) : ℝ := ∑ i, w i * s i * (b i * (1 - a i))

/-- The success of the selected answers less the success of the baseline's. -/
theorem selected_sub_baseline (w s a b : I → ℝ) :
    ∑ i, w i * (s i * a i + (1 - s i) * b i) - ∑ i, w i * b i = gain w s a b := by
  unfold gain
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The gain is what is recovered less what is harmed. Pages where both answers are
faithful, or neither, do not enter. -/
theorem gain_eq_rescue_sub_harm (w s a b : I → ℝ) :
    gain w s a b = rescue w s a b - harm w s a b := by
  unfold gain rescue harm
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The gain needs no pairwise label: it is the alternative's faithfulness on the
switched pages less the baseline's on the same pages. -/
theorem gain_eq_marginals (w s a b : I → ℝ) :
    gain w s a b = ∑ i, w i * s i * a i - ∑ i, w i * s i * b i := by
  unfold gain
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Replacing an answer that was already faithful is a harm or a change of surface. -/
theorem replaced_faithful_split (w s a b : I → ℝ) :
    ∑ i, w i * s i * b i = harm w s a b + ∑ i, w i * s i * (a i * b i) := by
  unfold harm
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem rescue_nonneg (w s a b : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, 0 ≤ s i)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, b i ≤ 1) : 0 ≤ rescue w s a b :=
  Finset.sum_nonneg fun i _ =>
    mul_nonneg (mul_nonneg (hw i) (hs i)) (mul_nonneg (ha i) (by linarith [hb i]))

theorem harm_nonneg (w s a b : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, 0 ≤ s i)
    (ha : ∀ i, a i ≤ 1) (hb : ∀ i, 0 ≤ b i) : 0 ≤ harm w s a b :=
  Finset.sum_nonneg fun i _ =>
    mul_nonneg (mul_nonneg (hw i) (hs i)) (mul_nonneg (hb i) (by linarith [ha i]))

/-- No selector recovers more than the alternative's exclusive successes. -/
theorem rescue_le_exclusive (w s a b : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, s i ≤ 1)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, b i ≤ 1) :
    rescue w s a b ≤ ∑ i, w i * (a i * (1 - b i)) := by
  unfold rescue
  refine Finset.sum_le_sum fun i _ => ?_
  have hx : 0 ≤ a i * (1 - b i) := mul_nonneg (ha i) (by linarith [hb i])
  have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hs i) (hw i)) hx
  simpa using this

/-- No selector harms more than the baseline's exclusive successes. -/
theorem harm_le_exclusive (w s a b : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, s i ≤ 1)
    (ha : ∀ i, a i ≤ 1) (hb : ∀ i, 0 ≤ b i) :
    harm w s a b ≤ ∑ i, w i * (b i * (1 - a i)) := by
  unfold harm
  refine Finset.sum_le_sum fun i _ => ?_
  have hx : 0 ≤ b i * (1 - a i) := mul_nonneg (hb i) (by linarith [ha i])
  have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hs i) (hw i)) hx
  simpa using this

/-- The union of the two writers is a ceiling for every selector. -/
theorem gain_le_exclusive (w s a b : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hs : ∀ i, 0 ≤ s i ∧ s i ≤ 1) (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1) (hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1) :
    gain w s a b ≤ ∑ i, w i * (a i * (1 - b i)) := by
  rw [gain_eq_rescue_sub_harm]
  have h1 := rescue_le_exclusive w s a b hw (fun i => (hs i).2) (fun i => (ha i).1) (fun i => (hb i).2)
  have h2 := harm_nonneg w s a b hw (fun i => (hs i).1) (fun i => (ha i).2) (fun i => (hb i).1)
  linarith

/-- And the worst selector loses the baseline's exclusive successes, no more. -/
theorem neg_exclusive_le_gain (w s a b : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hs : ∀ i, 0 ≤ s i ∧ s i ≤ 1) (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1) (hb : ∀ i, 0 ≤ b i ∧ b i ≤ 1) :
    -(∑ i, w i * (b i * (1 - a i))) ≤ gain w s a b := by
  rw [gain_eq_rescue_sub_harm]
  have h1 := harm_le_exclusive w s a b hw (fun i => (hs i).2) (fun i => (ha i).2) (fun i => (hb i).1)
  have h2 := rescue_nonneg w s a b hw (fun i => (hs i).1) (fun i => (ha i).1) (fun i => (hb i).2)
  linarith

/-- With a share `t` of the alternative's exclusive successes caught and a share `f`
of the baseline's replaced, the selector gains exactly when `t / f` exceeds the ratio
of the two exclusive masses. -/
theorem gain_pos_iff_ratio (α β t f : ℝ) (hα : 0 < α) (hf : 0 < f) :
    0 < α * t - β * f ↔ β / α < t / f := by
  rw [div_lt_div_iff hα hf]
  constructor <;> intro h <;> nlinarith

/-! ## The best selector from a feature of the source -/

/-- The gain of switching on the levels in `S`: `α x` is the mass of pages at level
`x` where only the alternative is faithful, `β x` where only the baseline is. -/
def levelGain {X : Type*} (α β : X → ℝ) (S : Finset X) : ℝ := ∑ x in S, (α x - β x)

/-- No selector that reads the feature gains more than the positive parts. -/
theorem levelGain_le_best {X : Type*} [Fintype X] (α β : X → ℝ) (S : Finset X) :
    levelGain α β S ≤ ∑ x, max (α x - β x) 0 := by
  unfold levelGain
  calc ∑ x in S, (α x - β x) ≤ ∑ x in S, max (α x - β x) 0 :=
        Finset.sum_le_sum fun x _ => le_max_left _ _
    _ ≤ ∑ x, max (α x - β x) 0 :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S) fun x _ _ => le_max_right _ _

open Classical in
/-- Switching exactly where the alternative's exclusive mass is the larger attains it. -/
theorem best_attained {X : Type*} [Fintype X] (α β : X → ℝ) :
    levelGain α β (univ.filter fun x => β x < α x) = ∑ x, max (α x - β x) 0 := by
  unfold levelGain
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun x _ => ?_
  split_ifs with h
  · rw [max_eq_left (by linarith)]
  · rw [max_eq_right (by linarith [not_lt.mp h])]

/-- The best gain is half the difference of the two exclusive masses plus half the
distance between them as measures over the feature. -/
theorem best_formula {X : Type*} [Fintype X] (α β : X → ℝ) :
    ∑ x, max (α x - β x) 0 = (∑ x, (α x - β x) + ∑ x, |α x - β x|) / 2 := by
  rw [← Finset.sum_add_distrib, Finset.sum_div]
  refine Finset.sum_congr rfl fun x _ => ?_
  rcases le_total 0 (α x - β x) with h | h
  · rw [max_eq_left h, abs_of_nonneg h]; ring
  · rw [max_eq_right h, abs_of_nonpos h]; ring

/-- A selector beats the better of the two fixed writers exactly when the feature has
a reversal: a level where the alternative's exclusive successes outweigh the
baseline's and a level where they are outweighed. -/
theorem beats_fixed_iff_reversal {X : Type*} [Fintype X] (α β : X → ℝ) :
    max (∑ x, (α x - β x)) 0 < ∑ x, max (α x - β x) 0 ↔
      (∃ x, β x < α x) ∧ (∃ y, α y < β y) := by
  constructor
  · intro h
    constructor
    · by_contra hx
      push_neg at hx
      have zero : ∑ x, max (α x - β x) 0 = 0 :=
        Finset.sum_eq_zero fun x _ => max_eq_right (by linarith [hx x])
      rw [zero] at h
      exact absurd h (not_lt.mpr (le_max_right _ _))
    · by_contra hy
      push_neg at hy
      have same : ∑ x, max (α x - β x) 0 = ∑ x, (α x - β x) :=
        Finset.sum_congr rfl fun x _ => max_eq_left (by linarith [hy x])
      rw [same] at h
      exact absurd h (not_lt.mpr (le_max_left _ _))
  · rintro ⟨⟨x, hx⟩, ⟨y, hy⟩⟩
    have nonneg : ∀ z, 0 ≤ max (α z - β z) 0 := fun z => le_max_right _ _
    have hpos : 0 < ∑ z, max (α z - β z) 0 :=
      lt_of_lt_of_le (by linarith : (0 : ℝ) < α x - β x)
        (le_trans (le_max_left _ _)
          (Finset.single_le_sum (fun z _ => nonneg z) (Finset.mem_univ x)))
    have hmore : ∑ z, (α z - β z) < ∑ z, max (α z - β z) 0 :=
      Finset.sum_lt_sum (fun z _ => le_max_left _ _)
        ⟨y, Finset.mem_univ y, by rw [max_eq_right (by linarith)]; linarith⟩
    exact max_lt hmore hpos

/-- A feature along which the two exclusive masses keep one proportion gives no
selector anything over the better fixed writer. -/
theorem no_reversal_no_gain {X : Type*} [Fintype X] (α β : X → ℝ)
    (h : (∀ x, β x ≤ α x) ∨ (∀ x, α x ≤ β x)) :
    ∑ x, max (α x - β x) 0 = max (∑ x, (α x - β x)) 0 := by
  refine le_antisymm (not_lt.mp fun lt => ?_) ?_
  · obtain ⟨⟨x, hx⟩, ⟨y, hy⟩⟩ := (beats_fixed_iff_reversal α β).mp lt
    rcases h with h | h
    · exact absurd hy (not_lt.mpr (h y))
    · exact absurd hx (not_lt.mpr (h x))
  · exact max_le (Finset.sum_le_sum fun x _ => le_max_left _ _)
      (Finset.sum_nonneg fun x _ => le_max_right _ _)

/-! ## Labels that are wrong, missing, or forced -/

/-- Labels of the two exclusive kinds exchanged at rate `ε` shrink the margin. -/
theorem noise_shrinks_margin (ε α β : ℝ) :
    ((1 - ε) * α + ε * β) - ((1 - ε) * β + ε * α) = (1 - 2 * ε) * (α - β) := by ring

/-- So the gain of any selector, measured with such labels, is the true gain shrunk. -/
theorem noisy_gain {X : Type*} (ε : ℝ) (α β : X → ℝ) (S : Finset X) :
    levelGain (fun x => (1 - ε) * α x + ε * β x) (fun x => (1 - ε) * β x + ε * α x) S =
      (1 - 2 * ε) * levelGain α β S := by
  unfold levelGain
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun x _ => by ring

/-- Below one half the best selector read from exchanged labels is the true one. -/
theorem noisy_selector_same (ε α β : ℝ) (hε : ε < 1 / 2) :
    (1 - ε) * β + ε * α < (1 - ε) * α + ε * β ↔ β < α := by
  have pos : 0 < 1 - 2 * ε := by linarith
  constructor
  · intro h
    have h' : 0 < (1 - 2 * ε) * (α - β) := by linarith
    have := (mul_pos_iff_of_pos_left pos).mp h'
    linarith
  · intro h
    have := mul_pos pos (sub_pos.mpr h)
    linarith

/-- A gain measured with exchanged labels and found nonnegative understates the true one. -/
theorem true_gain_ge_noisy (ε G : ℝ) (h0 : 0 ≤ ε) (h1 : ε < 1 / 2)
    (hG : 0 ≤ (1 - 2 * ε) * G) : (1 - 2 * ε) * G ≤ G := by
  have pos : 0 < 1 - 2 * ε := by linarith
  have G0 : 0 ≤ G := by
    by_contra h
    push_neg at h
    have := mul_neg_of_pos_of_neg pos h
    linarith
  nlinarith

/-- With a share `m i` of page `i` adjudicated, the gain is at least the adjudicated
part less every switched page left unadjudicated. -/
theorem gain_ge_adjudicated (w s a b m : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, 0 ≤ s i)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, b i ≤ 1) (hm : ∀ i, m i ≤ 1) :
    ∑ i, w i * s i * m i * (a i - b i) - ∑ i, w i * s i * (1 - m i) ≤ gain w s a b := by
  unfold gain
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h1 : 0 ≤ w i * s i * (1 - m i) :=
    mul_nonneg (mul_nonneg (hw i) (hs i)) (by linarith [hm i])
  have h2 : 0 ≤ a i - b i + 1 := by linarith [ha i, hb i]
  nlinarith [mul_nonneg h1 h2]

/-- And at most the adjudicated part plus the same mass. -/
theorem gain_le_adjudicated (w s a b m : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, 0 ≤ s i)
    (ha : ∀ i, a i ≤ 1) (hb : ∀ i, 0 ≤ b i) (hm : ∀ i, m i ≤ 1) :
    gain w s a b ≤ ∑ i, w i * s i * m i * (a i - b i) + ∑ i, w i * s i * (1 - m i) := by
  unfold gain
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h1 : 0 ≤ w i * s i * (1 - m i) :=
    mul_nonneg (mul_nonneg (hw i) (hs i)) (by linarith [hm i])
  have h2 : 0 ≤ 1 - (a i - b i) := by linarith [ha i, hb i]
  nlinarith [mul_nonneg h1 h2]

/-- Pages adjudicated at one rate whatever their outcome give the gain by a division. -/
theorem adjudicated_at_one_rate (w s a b m : I → ℝ) (c : ℝ) (hm : ∀ i, m i = c) :
    ∑ i, w i * s i * m i * (a i - b i) = c * gain w s a b := by
  unfold gain
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by rw [hm i]; ring

/-- A forced preference is also given where both answers are faithful or neither is.
The margin of preferences then stands within that neutral mass of the true margin. -/
theorem margin_within_neutral (α β nC nB : ℝ) (hC : 0 ≤ nC) (hB : 0 ≤ nB) :
    |((α + nC) - (β + nB)) - (α - β)| ≤ nC + nB := by
  rw [abs_le]
  constructor <;> linarith

/-- So a margin of preferences larger than the neutral mass has the true sign. -/
theorem margin_beyond_neutral (α β nC nB : ℝ) (hB : 0 ≤ nB)
    (h : nC + nB < (α + nC) - (β + nB)) : β < α := by linarith

/-! ## Agreement with one reference -/

/-- The gain counted by exact agreement with a reference (`eC`, `eB`) differs from the
true gain by four masses over the switched pages: alternative answers that are
faithful without matching and baseline answers that match without being faithful
add; baseline answers faithful without matching and alternative answers that match
without being faithful subtract. -/
theorem gain_sub_reference (w s a b eC eB : I → ℝ) :
    gain w s a b - gain w s eC eB =
      ∑ i, w i * s i * (a i * (1 - eC i)) + ∑ i, w i * s i * (eB i * (1 - b i))
        - ∑ i, w i * s i * (b i * (1 - eB i)) - ∑ i, w i * s i * (eC i * (1 - a i)) := by
  unfold gain
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib,
    ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- A usable lower bound: the reference's gain less the switched baseline answers that
are faithful without matching and the switched alternative answers that match
without being faithful. -/
theorem gain_ge_reference (w s a b eC eB : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, 0 ≤ s i)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, b i ≤ 1) (hC : ∀ i, eC i ≤ 1) (hB : ∀ i, 0 ≤ eB i) :
    gain w s eC eB - ∑ i, w i * s i * (b i * (1 - eB i))
        - ∑ i, w i * s i * (eC i * (1 - a i)) ≤ gain w s a b := by
  have key := gain_sub_reference w s a b eC eB
  have p1 : 0 ≤ ∑ i, w i * s i * (a i * (1 - eC i)) := Finset.sum_nonneg fun i _ =>
    mul_nonneg (mul_nonneg (hw i) (hs i)) (mul_nonneg (ha i) (by linarith [hC i]))
  have p2 : 0 ≤ ∑ i, w i * s i * (eB i * (1 - b i)) := Finset.sum_nonneg fun i _ =>
    mul_nonneg (mul_nonneg (hw i) (hs i)) (mul_nonneg (hB i) (by linarith [hb i]))
  linarith

/-- Every reference is consistent with a truth in which each switched baseline answer
that does not match is faithful and no alternative answer is beyond its matches. -/
theorem reference_lower_attained (w s eC eB : I → ℝ) :
    gain w s eC (fun _ => 1) = gain w s eC eB - ∑ i, w i * s i * (1 - eB i) := by
  unfold gain
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- And with the truth in which every alternative answer is faithful and no baseline
answer is beyond its matches. -/
theorem reference_upper_attained (w s eC eB : I → ℝ) :
    gain w s (fun _ => 1) eB = gain w s eC eB + ∑ i, w i * s i * (1 - eC i) := by
  unfold gain
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Where neither switched answer matches its reference the reference counts no gain,
and the true gain may be all of the switched mass or all of it lost. -/
theorem silent_references (w s : I → ℝ) :
    gain w s (fun _ => 0) (fun _ => 0) = 0 ∧
      gain w s (fun _ => 1) (fun _ => 0) = ∑ i, w i * s i ∧
      gain w s (fun _ => 0) (fun _ => 1) = -∑ i, w i * s i := by
  unfold gain
  refine ⟨by simp, by simp, ?_⟩
  rw [← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-! ## A rule that abstains -/

/-- A rule loosens its threshold step by step while each step passes its own test.
If the first step without a gain fails its test, the rule stops at or before it. -/
theorem stops_before_first_bad (pass : ℕ → Prop) (K k₀ : ℕ)
    (taken : ∀ j < K, pass j) (fails : ¬ pass k₀) : K ≤ k₀ := by
  by_contra h
  exact fails (taken k₀ (not_le.mp h))

/-- Then every step taken gains, and so does the rule. No allowance for the number
of thresholds is needed: one test, of the first bad step, carries the risk. -/
theorem fixed_sequence_gain_nonneg (g : ℕ → ℝ) (pass : ℕ → Prop) (K k₀ : ℕ)
    (taken : ∀ j < K, pass j) (fails : ¬ pass k₀) (good : ∀ j < k₀, 0 ≤ g j) :
    0 ≤ ∑ j in Finset.range K, g j :=
  Finset.sum_nonneg fun j hj =>
    good j (lt_of_lt_of_le (Finset.mem_range.mp hj)
      (stops_before_first_bad pass K k₀ taken fails))

/-- If a selector does not gain, the chance that `m` switched pages on which the two
writers differ in faithfulness are all recoveries is at most `2⁻ᵐ`. -/
theorem all_recoveries_under_no_gain (ρ : ℝ) (m : ℕ) (h0 : 0 ≤ ρ) (h : ρ ≤ 1 / 2) :
    ρ ^ m ≤ (1 / 2) ^ m := pow_le_pow_left h0 h m

/-- Five recoveries without a harm is the least evidence at one chance in twenty;
three, the most an oracle finds on a panel with three exclusive successes, is not. -/
theorem five_recoveries_needed :
    (1 / 2 : ℝ) ^ 5 ≤ 1 / 20 ∧ (1 / 20 : ℝ) < (1 / 2) ^ 4 ∧ (1 / 20 : ℝ) < (1 / 2) ^ 3 := by
  norm_num

/-- With harm at rate `h` on the pages a rule switches, `m` of them show no harm
with chance at most `exp (−m h)`. -/
theorem no_harm_seen_le (h : ℝ) (m : ℕ) (h1 : h ≤ 1) :
    (1 - h) ^ m ≤ Real.exp (-(m * h)) := by
  have step : 1 - h ≤ Real.exp (-h) := by linarith [Real.add_one_le_exp (-h)]
  calc (1 - h) ^ m ≤ Real.exp (-h) ^ m := pow_le_pow_left (by linarith) step m
    _ = Real.exp (-(m * h)) := by
        rw [← Real.exp_nat_mul]
        congr 1
        ring

end IlmTheory.Selector
