import Mathlib
import IlmTheory.Price

/-!
# A count that starts from what the shorter context says

`IlmTheory.Price` prices the plainest count, Laplace's rule, which answers the first question at a new
context with one half and pays `log (n + 1)` over `n` answers. The learner does not count that way. Its
views stand in a chain, and a view answers from its own two counts together with what the shorter view
says. This file prices the plainest rule of that kind. With `a` yes and `b` no counted at a context, a
shorter context (the parent) that says yes with probability `π`, and a strength `s > 0`,

  `rule s π a b = (a + s π) / (a + b + s)`.

* `rule_first`: the first answer at a new context is given the parent's probability, not one half.
* `rule_shrinks`: afterwards the rule is the context's own rate shrunk toward the parent's, keeping the
  share `n / (n + s)` of its own after `n` answers. A partition drawn at random does the same with
  `s = q R` (`IlmTheory.Blind.estimate_flat_shrinks`).
* `rule_laplace`, `led_laplace`: Laplace's rule is the case of a parent that says one half with
  strength two.
* `one_sub_rule`, `led_swap`: exchanging yes and no exchanges `π` and `1 - π`.
* `led_mem`: the rule gives every run a probability between zero and one.
* `fact_written_once`: a context that gives the same answer `n + 1` times is given, for all of them
  together, a probability between `π exp (-s (1 - π) H_n)` and `π`, where `π` is what the parent gave
  the first and `H_n = 1 + 1/2 + ... + 1/n`. In logarithms: such a context pays what the shorter
  context charges for its first answer and at most `s (1 - π) H_n` more, the strength times the
  parent's doubt, however often it returns. Where the shorter context already expects the answer the
  longer one pays almost nothing for it at any strength. Under Laplace's rule the same context pays
  `log (n + 1)` (`laplace_all_yes`) whatever the shorter context knows.
* `led_all_no_ge`: the same for the other answer, with the parent's `π` in the place of its doubt.
* `exception_prob`: what a small strength costs. After `a` equal answers the other answer has
  probability `s (1 - π) / (a + s)`: a context whose answers change pays about `log (1 / s)` at each
  change. The strength trades `s (1 - π) H_n` at contexts that hold a fact against `log (1 / s)` at
  contexts that do not. Measured on the text (`scripts/measure_price_of_chain.py`) one strength for all
  cells is best near two; the learner's units learn the trade for each view and state of the counts.
-/

namespace IlmTheory.Parent

open Finset BigOperators

/-- With `a` yes and `b` no counted, a parent that says yes with probability `π`, and strength `s`. -/
noncomputable def rule (s π : ℝ) (a b : ℕ) : ℝ := ((a : ℝ) + s * π) / ((a : ℝ) + b + s)

/-- The probability the rule gives a run of answers, starting from `a` yes and `b` no already counted. -/
noncomputable def led (s π : ℝ) : ℕ → ℕ → List Bool → ℝ
  | _, _, [] => 1
  | a, b, true :: l => rule s π a b * led s π (a + 1) b l
  | a, b, false :: l => (1 - rule s π a b) * led s π a (b + 1) l

/-- The first answer at a new context is given the probability the parent gives it. -/
theorem rule_first (s π : ℝ) (hs : s ≠ 0) : rule s π 0 0 = π := by
  unfold rule
  simp only [Nat.cast_zero, zero_add]
  field_simp

/-- Exchanging yes and no exchanges the parent's probability with its complement. -/
theorem one_sub_rule (s π : ℝ) (a b : ℕ) (h : (a : ℝ) + b + s ≠ 0) :
    1 - rule s π a b = rule s (1 - π) b a := by
  unfold rule
  have h' : (b : ℝ) + a + s ≠ 0 := by rwa [add_comm (b : ℝ) a]
  rw [one_sub_div h, div_eq_div_iff h h']
  ring

/-- Laplace's rule is the case of a parent that says one half with strength two. -/
theorem rule_laplace (a b : ℕ) : rule 2 (1 / 2) a b = ((a : ℝ) + 1) / ((a : ℝ) + b + 2) := by
  unfold rule
  norm_num

theorem rule_nonneg (s π : ℝ) (a b : ℕ) (hs : 0 < s) (hπ : 0 ≤ π) : 0 ≤ rule s π a b := by
  unfold rule
  positivity

theorem rule_le_one (s π : ℝ) (a b : ℕ) (hs : 0 < s) (hπ : π ≤ 1) : rule s π a b ≤ 1 := by
  unfold rule
  have hd : (0 : ℝ) < (a : ℝ) + b + s := by positivity
  rw [div_le_one hd]
  nlinarith [Nat.cast_nonneg (α := ℝ) b, mul_nonneg hs.le (sub_nonneg.mpr hπ)]

/-- After `n` answers the rule is the context's own rate shrunk toward the parent's, keeping the share
`n / (n + s)` of its own. -/
theorem rule_shrinks (s π : ℝ) (a b : ℕ) (hs : 0 ≤ s) (hn : 0 < a + b) :
    rule s π a b = ((a : ℝ) + b) / ((a : ℝ) + b + s) * ((a : ℝ) / ((a : ℝ) + b))
      + (1 - ((a : ℝ) + b) / ((a : ℝ) + b + s)) * π := by
  unfold rule
  have h1 : (0 : ℝ) < (a : ℝ) + b := by exact_mod_cast hn
  field_simp
  ring

/-- After `a` equal answers the other answer has probability `s (1 - π) / (a + s)`. -/
theorem exception_prob (s π : ℝ) (a : ℕ) (h : (a : ℝ) + s ≠ 0) :
    1 - rule s π a 0 = s * (1 - π) / ((a : ℝ) + s) := by
  unfold rule
  simp only [Nat.cast_zero, add_zero]
  rw [one_sub_div h]
  congr 1
  ring

/-- The rule gives every run a probability between zero and one. -/
theorem led_mem (s π : ℝ) (hs : 0 < s) (h0 : 0 ≤ π) (h1 : π ≤ 1) (l : List Bool) :
    ∀ a b : ℕ, 0 ≤ led s π a b l ∧ led s π a b l ≤ 1 := by
  induction l with
  | nil => intro _ _; simp [led]
  | cons x l ih =>
    intro a b
    have r0 := rule_nonneg s π a b hs h0
    have r1 := rule_le_one s π a b hs h1
    cases x
    · obtain ⟨i0, i1⟩ := ih a (b + 1)
      simp only [led]
      constructor
      · exact mul_nonneg (by linarith) i0
      · calc (1 - rule s π a b) * led s π a (b + 1) l ≤ 1 * 1 :=
              mul_le_mul (by linarith) i1 i0 (by norm_num)
          _ = 1 := by norm_num
    · obtain ⟨i0, i1⟩ := ih (a + 1) b
      simp only [led]
      constructor
      · exact mul_nonneg r0 i0
      · calc rule s π a b * led s π (a + 1) b l ≤ 1 * 1 := mul_le_mul r1 i1 i0 (by norm_num)
          _ = 1 := by norm_num

/-- A run that begins with yes is given at most what the parent gave that first answer. -/
theorem led_first_yes_le (s π : ℝ) (hs : 0 < s) (h0 : 0 ≤ π) (h1 : π ≤ 1) (l : List Bool) :
    led s π 0 0 (true :: l) ≤ π := by
  simp only [led]
  rw [rule_first s π hs.ne']
  have h := (led_mem s π hs h0 h1 l (0 + 1) 0).2
  calc π * led s π (0 + 1) 0 l ≤ π * 1 := mul_le_mul_of_nonneg_left h h0
    _ = π := mul_one π

/-- Laplace's rule, run by run, is the rule of a parent that says one half with strength two. -/
theorem led_laplace (l : List Bool) :
    ∀ a b : ℕ, led 2 (1 / 2) a b l = IlmTheory.Price.counted a b l := by
  induction l with
  | nil => intro _ _; simp [led, IlmTheory.Price.counted]
  | cons x l ih =>
    intro a b
    have h : ((a : ℝ) + b + 2) ≠ 0 := by positivity
    cases x
    · simp only [led, IlmTheory.Price.counted]
      rw [ih a (b + 1), rule_laplace a b, one_sub_div h]
      congr 1
      congr 1
      ring
    · simp only [led, IlmTheory.Price.counted]
      rw [ih (a + 1) b, rule_laplace a b]

/-- Under Laplace's rule a context that gives the same answer `n` times is given `1 / (n + 1)`. -/
theorem laplace_all_yes (n : ℕ) :
    IlmTheory.Price.counted 0 0 (List.replicate n true) = 1 / ((n : ℝ) + 1) := by
  rw [IlmTheory.Price.counted_eq]
  have h1 : (List.replicate n true).count true = n := by simp
  have h2 : (List.replicate n true).count false = 0 := by
    rw [List.count_eq_zero]
    intro h
    exact absurd (List.eq_of_mem_replicate h) (by decide)
  rw [h1, h2, List.length_replicate, Nat.factorial_zero, Nat.factorial_succ]
  push_cast
  have hf : (n.factorial : ℝ) ≠ 0 := by positivity
  have hn : ((n : ℝ) + 1) ≠ 0 := by positivity
  rw [div_eq_div_iff (mul_ne_zero hn hf) hn]
  ring

theorem exp_neg_le (a s : ℝ) (ha : 0 < a) (hs : 0 ≤ s) : Real.exp (-(s / a)) ≤ a / (a + s) := by
  have h1 : s / a + 1 ≤ Real.exp (s / a) := Real.add_one_le_exp (s / a)
  have he : 0 < Real.exp (s / a) := Real.exp_pos _
  have hd : 0 < a + s := by linarith
  have ha' : a ≠ 0 := ha.ne'
  have h3 : a * (s / a + 1) = s + a := by field_simp
  rw [Real.exp_neg, inv_eq_one_div, div_le_div_iff he hd]
  have h4 := mul_le_mul_of_nonneg_left h1 ha.le
  linarith

/-- A run of equal answers at a context that already holds `a ≥ 1` of them: each costs at most the
strength times the parent's doubt, `s (1 - π)`, over the answers counted. -/
theorem led_all_yes_ge (s π : ℝ) (hs : 0 ≤ s) (h0 : 0 ≤ π) (h1 : π ≤ 1) (n : ℕ) :
    ∀ a : ℕ, 1 ≤ a →
      Real.exp (-(s * (1 - π) * ∑ i in range n, (1 : ℝ) / ((a : ℝ) + i)))
        ≤ led s π a 0 (List.replicate n true) := by
  have hq : 0 ≤ s * (1 - π) := mul_nonneg hs (sub_nonneg.mpr h1)
  have hsp : 0 ≤ s * π := mul_nonneg hs h0
  induction n with
  | zero => intro a _; simp [led]
  | succ n ih =>
    intro a ha
    have ha' : (0 : ℝ) < a := by exact_mod_cast ha
    have ha2 : (0 : ℝ) < (a : ℝ) + s * π := by linarith
    have hstep : Real.exp (-(s * (1 - π) / a)) ≤ rule s π a 0 := by
      have e1 : Real.exp (-(s * (1 - π) / a)) ≤ Real.exp (-(s * (1 - π) / ((a : ℝ) + s * π))) := by
        apply Real.exp_le_exp.mpr
        apply neg_le_neg
        rw [div_le_div_iff ha2 ha']
        nlinarith [mul_nonneg hq hsp]
      have e2 := exp_neg_le ((a : ℝ) + s * π) (s * (1 - π)) ha2 hq
      have e3 : ((a : ℝ) + s * π) / ((a : ℝ) + s * π + s * (1 - π)) = rule s π a 0 := by
        unfold rule
        simp only [Nat.cast_zero, add_zero]
        congr 1
        ring
      rw [e3] at e2
      exact le_trans e1 e2
    have hsum : ∑ i in range n, (1 : ℝ) / ((a : ℝ) + ((i + 1 : ℕ) : ℝ))
        = ∑ i in range n, (1 : ℝ) / (((a + 1 : ℕ) : ℝ) + i) := by
      apply Finset.sum_congr rfl
      intro i _
      congr 1
      push_cast
      ring
    have ih' := ih (a + 1) (by omega)
    rw [List.replicate_succ]
    simp only [led]
    rw [Finset.sum_range_succ', hsum]
    simp only [Nat.cast_zero, add_zero]
    have hsplit : -(s * (1 - π) * (∑ i in range n, (1 : ℝ) / (((a + 1 : ℕ) : ℝ) + i) + 1 / (a : ℝ)))
        = -(s * (1 - π) / a) + -(s * (1 - π) * ∑ i in range n, (1 : ℝ) / (((a + 1 : ℕ) : ℝ) + i)) := by
      ring
    rw [hsplit, Real.exp_add]
    exact mul_le_mul hstep ih' (Real.exp_pos _).le (le_trans (Real.exp_pos _).le hstep)

/-- The rule does not care which answer is called yes. -/
theorem led_swap (s π : ℝ) (hs : 0 < s) (l : List Bool) :
    ∀ a b : ℕ, led s π a b l = led s (1 - π) b a (l.map fun x => !x) := by
  induction l with
  | nil => intro _ _; simp [led]
  | cons x l ih =>
    intro a b
    have hd : (a : ℝ) + b + s ≠ 0 := by positivity
    have hd' : (b : ℝ) + a + s ≠ 0 := by positivity
    cases x
    · simp only [List.map_cons, Bool.not_false, led]
      rw [ih a (b + 1), one_sub_rule s π a b hd]
    · simp only [List.map_cons, Bool.not_true, led]
      rw [ih (a + 1) b, one_sub_rule s (1 - π) b a hd', sub_sub_cancel]

/-- The same for the other answer: each costs at most `s π` over the answers counted. -/
theorem led_all_no_ge (s π : ℝ) (hs : 0 < s) (h0 : 0 ≤ π) (h1 : π ≤ 1) (n b : ℕ) (hb : 1 ≤ b) :
    Real.exp (-(s * π * ∑ i in range n, (1 : ℝ) / ((b : ℝ) + i)))
      ≤ led s π 0 b (List.replicate n false) := by
  rw [led_swap s π hs]
  have h : (List.replicate n false).map (fun x => !x) = List.replicate n true := by simp
  rw [h]
  have h2 := led_all_yes_ge s (1 - π) hs.le (by linarith) (by linarith) n b hb
  rwa [sub_sub_cancel] at h2

/-- **A fact is paid for once.** A context that gives the same answer `n + 1` times is given, for all
of them together, at least `π exp (-s (1 - π) H_n)` and at most `π`, where `π` is what the shorter
context gave its first answer and `H_n = 1 + 1/2 + ... + 1/n`. -/
theorem fact_written_once (s π : ℝ) (hs : 0 < s) (h0 : 0 ≤ π) (h1 : π ≤ 1) (n : ℕ) :
    π * Real.exp (-(s * (1 - π) * ∑ i in range n, (1 : ℝ) / ((1 : ℝ) + i)))
        ≤ led s π 0 0 (List.replicate (n + 1) true)
      ∧ led s π 0 0 (List.replicate (n + 1) true) ≤ π := by
  constructor
  · rw [List.replicate_succ]
    simp only [led]
    rw [rule_first s π hs.ne']
    have h := led_all_yes_ge s π hs.le h0 h1 n (0 + 1) (le_refl 1)
    simp only [zero_add, Nat.cast_one] at h
    exact mul_le_mul_of_nonneg_left h h0
  · rw [List.replicate_succ]
    exact led_first_yes_le s π hs h0 h1 _

end IlmTheory.Parent
