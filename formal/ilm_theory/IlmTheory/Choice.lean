/-
Choosing among a short list by a softmax, with one step a sign.

`IlmTheory.Candidates` says what a part that names a few candidates hands to a learner that asks questions.
This file is about how such a part learns. A candidate's score is linear in what is learned (a vector of the
candidate against the field of the passage, a weight for each list of followers against the logarithm of the
candidate's share there, a bias), the scores go through a softmax over the candidates of the moment, and after
every sign the learned numbers move one step against the slope of the loss of the sign that came. Nothing is
propagated backward and no sign is read twice.

* `prob_sum`, `prob_pos`, `loss_eq_neg_log_prob` : the softmax over a list is a distribution over the list and
  the loss is the code length of the sign that came.
* `lse_above_tangent`, `loss_above_tangent` : the loss lies above its tangent at any scores; the slope in the
  score of a candidate is its probability, less one for the sign that came.
* `direction_norm_le` : the step's direction is no longer than twice the longest feature vector, whatever the
  list, however long it is.
* `choice_within_best_fixed` : over any text, with any lists, the part's total loss exceeds that of the best
  fixed numbers in hindsight by at most `‖w₀ - u‖² / (2η) + 2 η T X²`: a bound in the square root of the number
  of signs for the right step, so the excess for each sign goes to nothing.
* `choice_within_best_feature` : in particular the part is never far behind any one of its features used alone,
  such as one list of followers scored by its counts.
-/
import Mathlib
import IlmTheory.Mixer

open Finset BigOperators

namespace IlmTheory.Choice

variable {K : Type*}

/-- The logarithm of the summed exponentials of the scores of a list. -/
noncomputable def lse (C : Finset K) (s : K → ℝ) : ℝ := Real.log (∑ j in C, Real.exp (s j))

/-- The probability a softmax over the list gives a candidate. -/
noncomputable def prob (C : Finset K) (s : K → ℝ) (j : K) : ℝ := Real.exp (s j) / ∑ i in C, Real.exp (s i)

/-- The loss of the list when `k` came. -/
noncomputable def loss (C : Finset K) (s : K → ℝ) (k : K) : ℝ := lse C s - s k

theorem sum_exp_pos (C : Finset K) (hC : C.Nonempty) (s : K → ℝ) : 0 < ∑ j in C, Real.exp (s j) :=
  Finset.sum_pos (fun j _ => Real.exp_pos (s j)) hC

/-- Every candidate has some probability. -/
theorem prob_pos (C : Finset K) (hC : C.Nonempty) (s : K → ℝ) (j : K) : 0 < prob C s j :=
  div_pos (Real.exp_pos (s j)) (sum_exp_pos C hC s)

/-- The probabilities of the candidates sum to one. -/
theorem prob_sum (C : Finset K) (hC : C.Nonempty) (s : K → ℝ) : ∑ j in C, prob C s j = 1 := by
  unfold prob
  rw [← Finset.sum_div]
  exact div_self (sum_exp_pos C hC s).ne'

/-- The loss is the code length of the sign that came. -/
theorem loss_eq_neg_log_prob (C : Finset K) (hC : C.Nonempty) (s : K → ℝ) (k : K) :
    loss C s k = -Real.log (prob C s k) := by
  unfold loss lse prob
  rw [Real.log_div (Real.exp_pos (s k)).ne' (sum_exp_pos C hC s).ne', Real.log_exp]
  ring

/-- The logarithm of the summed exponentials lies above its tangent: its slope in the score of a candidate is
the candidate's probability. -/
theorem lse_above_tangent (C : Finset K) (hC : C.Nonempty) (s s' : K → ℝ) :
    lse C s + ∑ j in C, prob C s j * (s' j - s j) ≤ lse C s' := by
  have hZ := sum_exp_pos C hC s
  have hZ' := sum_exp_pos C hC s'
  have hZne := hZ.ne'
  have hj : Real.exp (∑ j in C, prob C s j * (s' j - s j)) ≤ ∑ j in C, prob C s j * Real.exp (s' j - s j) := by
    have h := convexOn_exp.map_sum_le (t := C) (w := fun j => prob C s j) (p := fun j => s' j - s j)
      (fun j _ => (prob_pos C hC s j).le) (prob_sum C hC s) (fun j _ => Set.mem_univ _)
    simpa [smul_eq_mul] using h
  have hr : ∑ j in C, prob C s j * Real.exp (s' j - s j) = (∑ j in C, Real.exp (s' j)) / ∑ j in C, Real.exp (s j) := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro j _
    unfold prob
    rw [Real.exp_sub]
    field_simp
    ring
  rw [hr] at hj
  have hl := Real.log_le_log (Real.exp_pos _) hj
  rw [Real.log_exp, Real.log_div hZ'.ne' hZne] at hl
  unfold lse
  linarith

/-- The loss lies above its tangent: its slope in the score of a candidate is the candidate's probability, less
one for the sign that came. -/
theorem loss_above_tangent [DecidableEq K] (C : Finset K) (hC : C.Nonempty) (s s' : K → ℝ) (k : K) (hk : k ∈ C) :
    loss C s k + ∑ j in C, (prob C s j - if j = k then (1 : ℝ) else 0) * (s' j - s j) ≤ loss C s' k := by
  have h := lse_above_tangent C hC s s'
  have hone : ∑ j in C, (if j = k then (1 : ℝ) else 0) * (s' j - s j) = s' k - s k := by
    simp only [ite_mul, one_mul, zero_mul]
    rw [Finset.sum_ite_eq' C k (fun j => s' j - s j), if_pos hk]
  have hsplit : ∑ j in C, (prob C s j - if j = k then (1 : ℝ) else 0) * (s' j - s j)
      = ∑ j in C, prob C s j * (s' j - s j) - (s' k - s k) := by
    simp only [sub_mul, Finset.sum_sub_distrib]
    rw [hone]
  unfold loss
  rw [hsplit]
  linarith

/-! ### One step a sign, over any text -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- The direction of one step: each candidate's features, weighted by its probability less one for the sign
that came. -/
noncomputable def direction [DecidableEq K] (C : Finset K) (x : K → E) (w : E) (k : K) : E :=
  ∑ j in C, (prob C (fun i => ⟪w, x i⟫) j - if j = k then (1 : ℝ) else 0) • x j

/-- The direction is no longer than twice the longest feature vector, however long the list is. -/
theorem direction_norm_le [DecidableEq K] (C : Finset K) (x : K → E) (w : E) (k : K) (hk : k ∈ C) {X : ℝ}
    (hx : ∀ j ∈ C, ‖x j‖ ≤ X) : ‖direction C x w k‖ ≤ 2 * X := by
  have hC : C.Nonempty := ⟨k, hk⟩
  set s : K → ℝ := fun i => ⟪w, x i⟫
  have h1 : ∀ j ∈ C, ‖(prob C s j - if j = k then (1 : ℝ) else 0) • x j‖
      ≤ (prob C s j + if j = k then (1 : ℝ) else 0) * X := by
    intro j hj
    rw [norm_smul, Real.norm_eq_abs]
    have hp := (prob_pos C hC s j).le
    have ha : |prob C s j - if j = k then (1 : ℝ) else 0| ≤ prob C s j + if j = k then (1 : ℝ) else 0 := by
      split_ifs <;> rw [abs_le] <;> constructor <;> linarith
    have hnn : 0 ≤ prob C s j + if j = k then (1 : ℝ) else 0 := by
      split_ifs <;> linarith
    exact mul_le_mul ha (hx j hj) (norm_nonneg _) hnn
  have hsum : ∑ j in C, (prob C s j + if j = k then (1 : ℝ) else 0) * X = 2 * X := by
    rw [← Finset.sum_mul, Finset.sum_add_distrib, prob_sum C hC s, Finset.sum_ite_eq' C k (fun _ => (1 : ℝ)), if_pos hk]
    ring
  calc ‖direction C x w k‖
      ≤ ∑ j in C, ‖(prob C s j - if j = k then (1 : ℝ) else 0) • x j‖ := norm_sum_le _ _
    _ ≤ ∑ j in C, (prob C s j + if j = k then (1 : ℝ) else 0) * X := Finset.sum_le_sum h1
    _ = 2 * X := hsum

/-- **A part that chooses among a list is never far behind the best fixed numbers.** At every sign `t` there is
a list `C t` that holds the sign `y t` that comes, and each candidate `j` has features `x t j` no longer than
`X`; a candidate's score is the inner product of the learned numbers with its features. After every sign the
learned numbers move by `η` times the direction above. Then over any `T` signs, whatever they are and whatever
the lists were, the total loss exceeds that of any fixed numbers `u` by at most `‖w 0 - u‖² / (2η) + 2 η T X²`. -/
theorem choice_within_best_fixed [DecidableEq K] (C : ℕ → Finset K) (x : ℕ → K → E) (y : ℕ → K) (w : ℕ → E) (u : E)
    {η X : ℝ} (hη : 0 < η) (hy : ∀ t, y t ∈ C t) (hx : ∀ t, ∀ j ∈ C t, ‖x t j‖ ≤ X)
    (hstep : ∀ t, w (t + 1) = w t - η • direction (C t) (x t) (w t) (y t)) (T : ℕ) :
    ∑ t in range T, loss (C t) (fun j => ⟪w t, x t j⟫) (y t) - ∑ t in range T, loss (C t) (fun j => ⟪u, x t j⟫) (y t)
      ≤ ‖w 0 - u‖ ^ 2 / (2 * η) + 2 * η * T * X ^ 2 := by
  set g : ℕ → E := fun t => direction (C t) (x t) (w t) (y t) with hg
  have htel := Mixer.steps_telescope w g u hη hstep T
  have hterm : ∀ t, loss (C t) (fun j => ⟪w t, x t j⟫) (y t) - loss (C t) (fun j => ⟪u, x t j⟫) (y t) ≤ ⟪g t, w t - u⟫ := by
    intro t
    have hC : (C t).Nonempty := ⟨y t, hy t⟩
    have h := loss_above_tangent (C t) hC (fun j => ⟪w t, x t j⟫) (fun j => ⟪u, x t j⟫) (y t) (hy t)
    beta_reduce at h
    have hin : ⟪g t, w t - u⟫ = -∑ j in C t, (prob (C t) (fun i => ⟪w t, x t i⟫) j - if j = y t then (1 : ℝ) else 0)
        * (⟪u, x t j⟫ - ⟪w t, x t j⟫) := by
      rw [hg]
      simp only [direction, sum_inner, real_inner_smul_left, inner_sub_right]
      rw [← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro j _
      rw [real_inner_comm (w t) (x t j), real_inner_comm u (x t j)]
      ring
    rw [hin]
    linarith
  have hlen : ∀ t, ‖g t‖ ^ 2 ≤ 4 * X ^ 2 := by
    intro t
    have hn : ‖g t‖ ≤ 2 * X := direction_norm_le (C t) (x t) (w t) (y t) (hy t) (hx t)
    calc ‖g t‖ ^ 2 ≤ (2 * X) ^ 2 := pow_le_pow_left (norm_nonneg _) hn 2
      _ = 4 * X ^ 2 := by ring
  have hsum : ∑ t in range T, ‖g t‖ ^ 2 ≤ T * (4 * X ^ 2) := by
    calc ∑ t in range T, ‖g t‖ ^ 2 ≤ ∑ _t in range T, 4 * X ^ 2 := sum_le_sum fun t _ => hlen t
      _ = T * (4 * X ^ 2) := by simp
  calc ∑ t in range T, loss (C t) (fun j => ⟪w t, x t j⟫) (y t) - ∑ t in range T, loss (C t) (fun j => ⟪u, x t j⟫) (y t)
      = ∑ t in range T, (loss (C t) (fun j => ⟪w t, x t j⟫) (y t) - loss (C t) (fun j => ⟪u, x t j⟫) (y t)) := by
        rw [sum_sub_distrib]
    _ ≤ ∑ t in range T, ⟪g t, w t - u⟫ := sum_le_sum fun t _ => hterm t
    _ = (‖w 0 - u‖ ^ 2 - ‖w T - u‖ ^ 2) / (2 * η) + η / 2 * ∑ t in range T, ‖g t‖ ^ 2 := htel
    _ ≤ ‖w 0 - u‖ ^ 2 / (2 * η) + 2 * η * T * X ^ 2 := by
        have h2 : (‖w 0 - u‖ ^ 2 - ‖w T - u‖ ^ 2) / (2 * η) ≤ ‖w 0 - u‖ ^ 2 / (2 * η) := by
          apply div_le_div_of_nonneg_right _ (by positivity)
          nlinarith [sq_nonneg ‖w T - u‖]
        have h3 : η / 2 * ∑ t in range T, ‖g t‖ ^ 2 ≤ η / 2 * (T * (4 * X ^ 2)) :=
          mul_le_mul_of_nonneg_left hsum (by positivity)
        nlinarith [h2, h3]

/-- **Never far behind any one feature used alone.** When the learned numbers are a weight for each of `n`
features of a candidate, the fixed weights "all on feature `i`" score a candidate by that feature. So the part
is within the same bound of the softmax of any single feature over the lists: of one list of followers scored
by the logarithm of its shares, for one. -/
theorem choice_within_best_feature [DecidableEq K] {n : ℕ} (C : ℕ → Finset K) (x : ℕ → K → EuclideanSpace ℝ (Fin n))
    (y : ℕ → K) (w : ℕ → EuclideanSpace ℝ (Fin n)) (i : Fin n) {η X : ℝ} (hη : 0 < η) (hy : ∀ t, y t ∈ C t)
    (hx : ∀ t, ∀ j ∈ C t, ‖x t j‖ ≤ X)
    (hstep : ∀ t, w (t + 1) = w t - η • direction (C t) (x t) (w t) (y t)) (T : ℕ) :
    ∑ t in range T, loss (C t) (fun j => ⟪w t, x t j⟫) (y t) - ∑ t in range T, loss (C t) (fun j => x t j i) (y t)
      ≤ ‖w 0 - EuclideanSpace.single i (1 : ℝ)‖ ^ 2 / (2 * η) + 2 * η * T * X ^ 2 := by
  have h := choice_within_best_fixed C x y w (EuclideanSpace.single i (1 : ℝ)) hη hy hx hstep T
  simpa [EuclideanSpace.inner_single_left] using h

/-- With the step chosen for the length of the text, the excess over the best fixed numbers at distance `D`
is `2 D X √T`: for each sign it goes to nothing. -/
theorem bound_with_the_best_step {D X : ℝ} {T : ℕ} (hD : 0 < D) (hX : 0 < X) (hT : 0 < T) :
    D ^ 2 / (2 * (D / (2 * X * Real.sqrt T))) + 2 * (D / (2 * X * Real.sqrt T)) * T * X ^ 2 = 2 * D * X * Real.sqrt T := by
  have hT' : (0 : ℝ) < T := by exact_mod_cast hT
  have hsq : (T : ℝ) = Real.sqrt T * Real.sqrt T := (Real.mul_self_sqrt hT'.le).symm
  have h1 : D ^ 2 / (2 * (D / (2 * X * Real.sqrt T))) = D * X * Real.sqrt T := by
    field_simp
    ring
  have h2 : 2 * (D / (2 * X * Real.sqrt T)) * T * X ^ 2 = D * X * Real.sqrt T := by
    have h3 : 2 * (D / (2 * X * Real.sqrt T)) * T * X ^ 2
        = 2 * (D / (2 * X * Real.sqrt T)) * (Real.sqrt T * Real.sqrt T) * X ^ 2 := by rw [← hsq]
    rw [h3]
    field_simp
    linear_combination (-2 * D * X ^ 2) * (Real.mul_self_sqrt hT'.le)
  rw [h1, h2]
  ring

end IlmTheory.Choice
