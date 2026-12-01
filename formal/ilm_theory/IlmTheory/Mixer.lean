import Mathlib

/-!
# Units that learn while they read

The view mixer (`ilm/mixer.py`) predicts a sign by answering the yes/no questions on its
path through a tree. For one question every view offers an estimate; a unit adds the
estimates in the exponent with weights, says `squash` of the sum, and after the answer
moves its weights one small step. Nothing is propagated backward.

Proved here:

* the answers along a path give every sign a probability, and these sum to one
  (`paths_sum_to_one`), so a tree of questions is a model of the next sign;
* two views that are independent given the answer add in the exponent, exactly
  (`odds_multiply`, `evidence_adds_in_the_exponent`);
* anything computed from the signs already read may choose the distribution of the next sign, and the
  result is a model of texts (`any_view_of_the_past_is_a_model`); scores that overcount at each step
  overcount a text by a factor that compounds with its length (`overcount_compounds`);
* two learners may be mixed only over the same events: a mixture of two models is a model
  (`mixture_is_a_model`), and if one part's scores overcount by `δ` the mixture sums to `1 + a δ`
  (`mixture_with_overcount`), which is the mistake found and corrected in E64;
* the unit's loss is the cost in nats of its answer (`loss_of_yes`, `loss_of_no`),
  lies above each of its tangents (`loss_above_tangent`) and is therefore convex in the
  weights: no weights are better than those a tangent step heads for;
* the steps telescope (`steps_telescope`), so over any text whatever, with no
  assumption about where it came from, the unit's total loss is within
  `‖w₀ - u‖² / (2η) + η T X² / 2` of the loss of any fixed weights `u` chosen with
  hindsight (`unit_within_best_fixed_weights`); with the step chosen for the length this
  is `‖u‖ X √T`, which per answer goes to nothing (`excess_per_answer_vanishes`);
* in particular a joining unit is within the same bound of its best single view
  (`join_within_best_view`).
-/

namespace IlmTheory.Mixer

open Finset

/-! ### A tree of questions is a model of the next sign -/

/-- A tree of yes/no questions: at a leaf stands a sign; at a fork, the probability of "yes". -/
inductive Tree (α : Type) where
  | leaf : α → Tree α
  | fork : ℝ → Tree α → Tree α → Tree α

/-- The probability a tree gives to each of its leaves, as a list: the product of the answers on the path. -/
def Tree.leaves {α : Type} : Tree α → List (α × ℝ)
  | .leaf a => [(a, 1)]
  | .fork p yes no => (yes.leaves.map fun x => (x.1, p * x.2)) ++ (no.leaves.map fun x => (x.1, (1 - p) * x.2))

/-- The probabilities of all the signs of a tree sum to one, whatever the answers' probabilities are. -/
theorem paths_sum_to_one {α : Type} (t : Tree α) : (t.leaves.map Prod.snd).sum = 1 := by
  induction t with
  | leaf _ => simp [Tree.leaves]
  | fork p yes no hy hn =>
    have h : ∀ (c : ℝ) (l : List (α × ℝ)), ((l.map fun x => (x.1, c * x.2)).map Prod.snd).sum = c * (l.map Prod.snd).sum := by
      intro c l
      induction l with
      | nil => simp
      | cons x xs ih =>
        simp only [List.map_cons, List.sum_cons]
        rw [ih]
        ring
    simp only [Tree.leaves, List.map_append, List.sum_append, h, hy, hn]
    ring

/-! ### Independent evidence adds in the exponent -/

/-- The odds of "yes" after seeing two things that are independent given the answer are the odds after
each, multiplied, over the odds before either. `π`: probability of yes beforehand; `a₁ a₀`: how likely the
first thing is under yes and under no; `b₁ b₀`: the second. -/
theorem odds_multiply {π a₁ a₀ b₁ b₀ : ℝ} (hπ : 0 < π) (hπ' : π < 1) (ha₀ : 0 < a₀) (hb₀ : 0 < b₀) :
    (π * a₁ * b₁) / ((1 - π) * a₀ * b₀) = ((π * a₁) / ((1 - π) * a₀)) * ((π * b₁) / ((1 - π) * b₀)) / (π / (1 - π)) := by
  have h1 : 0 < 1 - π := by linarith
  field_simp
  ring

/-- The same in the exponent: the log odds given both are the log odds given each, added, less the log
odds beforehand. This is what a unit with weights one computes. -/
theorem evidence_adds_in_the_exponent {π a₁ a₀ b₁ b₀ : ℝ} (hπ : 0 < π) (hπ' : π < 1) (ha₁ : 0 < a₁) (ha₀ : 0 < a₀) (hb₁ : 0 < b₁) (hb₀ : 0 < b₀) :
    Real.log ((π * a₁ * b₁) / ((1 - π) * a₀ * b₀))
      = Real.log ((π * a₁) / ((1 - π) * a₀)) + Real.log ((π * b₁) / ((1 - π) * b₀)) - Real.log (π / (1 - π)) := by
  have h1 : 0 < 1 - π := by linarith
  rw [odds_multiply (a₁ := a₁) (b₁ := b₁) hπ hπ' ha₀ hb₀]
  have hA : 0 < (π * a₁) / ((1 - π) * a₀) := by positivity
  have hB : 0 < (π * b₁) / ((1 - π) * b₀) := by positivity
  have hP : 0 < π / (1 - π) := by positivity
  rw [Real.log_div (by positivity) hP.ne', Real.log_mul hA.ne' hB.ne']

/-! ### Joining two learners: only over the same events -/

/-- A mixture of two models of the same events is a model: if each gives the events probabilities that
sum to one, so does the mixture, whatever the share. -/
theorem mixture_is_a_model {ι : Type*} (s : Finset ι) (p q : ι → ℝ) (a : ℝ)
    (hp : ∑ i in s, p i = 1) (hq : ∑ i in s, q i = 1) : ∑ i in s, (a * p i + (1 - a) * q i) = 1 := by
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, hp, hq]
  ring

/-- With a share between 0 and 1 the mixture of two models gives no event a negative probability. -/
theorem mixture_nonneg {p q a : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (ha : 0 ≤ a) (ha' : a ≤ 1) : 0 ≤ a * p + (1 - a) * q := by
  have : 0 ≤ 1 - a := by linarith
  positivity

/-- **Scores that overcount do not make a model.** If one part's scores sum to `1 + δ` over the events
(as when a token is scored by the probability of its characters, which are also the beginning of longer
tokens), the mixture's scores sum to `1 + a δ`: more than one by exactly the share times the overcount.
A loss computed from such a mixture credits that part with what it has not earned. -/
theorem mixture_with_overcount {ι : Type*} (s : Finset ι) (p q : ι → ℝ) (a δ : ℝ)
    (hp : ∑ i in s, p i = 1 + δ) (hq : ∑ i in s, q i = 1) : ∑ i in s, (a * p i + (1 - a) * q i) = 1 + a * δ := by
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, hp, hq]
  ring

/-- The probability that a text begins with a string is at least the probability that it begins with
that string followed by anything more: scoring a token by its characters also counts every longer token
that begins with them. `P` is the probability of each continuation `c` of the string. -/
theorem a_beginning_is_at_least_any_longer_token {ι : Type*} (s : Finset ι) (P : ι → ℝ) (hP : ∀ i ∈ s, 0 ≤ P i)
    {c : ι} (hc : c ∈ s) : P c ≤ ∑ i in s, P i :=
  single_le_sum hP hc

/-! ### Any view of the past keeps the learner a model -/

/-- The total score a predictor gives to all continuations of `n` signs after a history `h` (most recent
sign first): the sum, over the next sign, of its score times the total for what follows it. -/
noncomputable def total {α : Type*} [Fintype α] (q : List α → α → ℝ) : ℕ → List α → ℝ
  | 0, _ => 1
  | n + 1, h => ∑ a, q h a * total q n (a :: h)

/-- If after every history the scores of the next signs sum to one, the scores of all texts of any
length sum to one: the predictor is a model of texts. -/
theorem all_texts_sum_to_one {α : Type*} [Fintype α] (q : List α → α → ℝ) (hq : ∀ h, ∑ a, q h a = 1)
    (n : ℕ) (h : List α) : total q n h = 1 := by
  induction n generalizing h with
  | zero => rfl
  | succ n ih => simp [total, ih, hq]

/-- **Any view of the past keeps the learner a model.** Whatever is computed from the signs already
read (the last few signs, the passage, how long the clause has run, what is open, which class of signs
was last met) may choose the distribution of the next sign. The result is a model of texts. -/
theorem any_view_of_the_past_is_a_model {α κ : Type*} [Fintype α] (view : List α → κ) (r : κ → α → ℝ)
    (hr : ∀ k, ∑ a, r k a = 1) (n : ℕ) (h : List α) : total (fun h a => r (view h) a) n h = 1 :=
  all_texts_sum_to_one _ (fun h => hr (view h)) n h

/-- Scores that overcount by `δ` at every step overcount a text of `n` signs by the factor
`(1 + δ) ^ n`: the fault compounds with length. -/
theorem overcount_compounds {α : Type*} [Fintype α] (q : List α → α → ℝ) (δ : ℝ)
    (hq : ∀ h, ∑ a, q h a = 1 + δ) (n : ℕ) (h : List α) : total q n h = (1 + δ) ^ n := by
  induction n generalizing h with
  | zero => simp [total]
  | succ n ih =>
    simp only [total, ih]
    rw [← Finset.sum_mul, hq]
    ring

/-! ### One unit -/

/-- What a unit says when its weighted sum is `z`. -/
noncomputable def squash (z : ℝ) : ℝ := Real.exp z / (1 + Real.exp z)

/-- The loss of a unit whose sum is `z` when the answer is `y` (1 for yes, 0 for no). -/
noncomputable def loss (y z : ℝ) : ℝ := Real.log (1 + Real.exp z) - y * z

theorem squash_pos (z : ℝ) : 0 < squash z := by unfold squash; positivity

theorem squash_lt_one (z : ℝ) : squash z < 1 := by
  unfold squash
  rw [div_lt_one (by positivity)]
  linarith [Real.exp_pos z]

/-- When the answer is yes the loss is the cost in nats of having said `squash z`. -/
theorem loss_of_yes (z : ℝ) : loss 1 z = -Real.log (squash z) := by
  unfold loss squash
  rw [Real.log_div (Real.exp_pos z).ne' (by positivity), Real.log_exp]
  ring

/-- When the answer is no the loss is the cost in nats of having said `1 - squash z` for no. -/
theorem loss_of_no (z : ℝ) : loss 0 z = -Real.log (1 - squash z) := by
  unfold loss squash
  have h : 1 - Real.exp z / (1 + Real.exp z) = 1 / (1 + Real.exp z) := by
    field_simp
  rw [h, Real.log_div one_ne_zero (by positivity), Real.log_one]
  ring

/-- The loss lies above its tangent at every point: moving the sum from `a` to `b` costs at least the
slope at `a`, which is `squash a - y`, times the move. -/
theorem loss_above_tangent (y a b : ℝ) : loss y a + (squash a - y) * (b - a) ≤ loss y b := by
  have hs0 : 0 ≤ squash a := (squash_pos a).le
  have hs1 : 0 ≤ 1 - squash a := by linarith [squash_lt_one a]
  -- the weighted mean of 1 and exp (b - a) is at least exp of the weighted mean of 0 and b - a
  have hconv := convexOn_exp.2 (Set.mem_univ (b - a)) (Set.mem_univ (0 : ℝ)) hs0 hs1 (by ring)
  simp only [smul_eq_mul, mul_zero, add_zero, Real.exp_zero, mul_one] at hconv
  have hsplit : 1 + Real.exp b = (1 + Real.exp a) * (squash a * Real.exp (b - a) + (1 - squash a)) := by
    unfold squash
    rw [Real.exp_sub]
    field_simp
    ring
  have hpos : 0 < squash a * Real.exp (b - a) + (1 - squash a) := by
    have := Real.exp_pos (squash a * (b - a))
    linarith
  have hlog : squash a * (b - a) ≤ Real.log (squash a * Real.exp (b - a) + (1 - squash a)) := by
    have := Real.log_le_log (Real.exp_pos _) hconv
    rwa [Real.log_exp] at this
  unfold loss
  rw [hsplit, Real.log_mul (by positivity) hpos.ne']
  nlinarith [hlog]

/-- The loss is convex in the sum, hence in the weights (the sum is linear in them): between two sums
it lies below the straight line. -/
theorem loss_convex (y a b θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) :
    loss y (θ * a + (1 - θ) * b) ≤ θ * loss y a + (1 - θ) * loss y b := by
  set m := θ * a + (1 - θ) * b with hm
  have ha := loss_above_tangent y m a
  have hb := loss_above_tangent y m b
  have h1' : 0 ≤ 1 - θ := by linarith
  have : θ * (loss y m + (squash m - y) * (a - m)) + (1 - θ) * (loss y m + (squash m - y) * (b - m)) = loss y m := by
    rw [hm]; ring
  nlinarith [mul_le_mul_of_nonneg_left ha h0, mul_le_mul_of_nonneg_left hb h1']

/-! ### A unit that takes one small step per answer, over any text -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- Steps `w (t+1) = w t - η • g t` telescope: what the directions `g t` gained against a fixed point `u`
is the distance closed, over `2η`, plus `η/2` times the squared lengths of the steps' directions. -/
theorem steps_telescope (w g : ℕ → E) (u : E) {η : ℝ} (hη : 0 < η) (hstep : ∀ t, w (t + 1) = w t - η • g t) (T : ℕ) :
    ∑ t in range T, ⟪g t, w t - u⟫ = (‖w 0 - u‖ ^ 2 - ‖w T - u‖ ^ 2) / (2 * η) + η / 2 * ∑ t in range T, ‖g t‖ ^ 2 := by
  induction T with
  | zero => simp
  | succ T ih =>
    rw [sum_range_succ, sum_range_succ, ih]
    have hw : w (T + 1) - u = (w T - u) - η • g T := by rw [hstep T]; abel
    have hsq : ‖w (T + 1) - u‖ ^ 2 = ‖w T - u‖ ^ 2 - 2 * (η * ⟪g T, w T - u⟫) + η ^ 2 * ‖g T‖ ^ 2 := by
      rw [hw, norm_sub_sq_real, real_inner_smul_right, real_inner_comm, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
    rw [hsq]
    field_simp
    ring

/-- **A unit is never far behind the best fixed weights.** Inputs `x t` no longer than `X`, answers
`y t` between 0 and 1, and a unit that after every answer moves its weights by `η` times its error times
its input. Then over any `T` answers, whatever they are, its total loss exceeds the total loss of any
fixed weights `u` by at most `‖w 0 - u‖² / (2η) + η T X² / 2`. -/
theorem unit_within_best_fixed_weights (x : ℕ → E) (y : ℕ → ℝ) (w : ℕ → E) (u : E) {η X : ℝ} (hη : 0 < η)
    (hy : ∀ t, 0 ≤ y t ∧ y t ≤ 1) (hx : ∀ t, ‖x t‖ ≤ X)
    (hstep : ∀ t, w (t + 1) = w t - η • ((squash ⟪w t, x t⟫ - y t) • x t)) (T : ℕ) :
    ∑ t in range T, loss (y t) ⟪w t, x t⟫ - ∑ t in range T, loss (y t) ⟪u, x t⟫
      ≤ ‖w 0 - u‖ ^ 2 / (2 * η) + η * T * X ^ 2 / 2 := by
  set g : ℕ → E := fun t => (squash ⟪w t, x t⟫ - y t) • x t with hg
  have htel := steps_telescope w g u hη hstep T
  -- each answer: the loss given up to `u` is at most what the step's direction gains against `u`
  have hterm : ∀ t, loss (y t) ⟪w t, x t⟫ - loss (y t) ⟪u, x t⟫ ≤ ⟪g t, w t - u⟫ := by
    intro t
    have h := loss_above_tangent (y t) ⟪w t, x t⟫ ⟪u, x t⟫
    have hin : ⟪g t, w t - u⟫ = (squash ⟪w t, x t⟫ - y t) * (⟪w t, x t⟫ - ⟪u, x t⟫) := by
      rw [hg]
      simp only [real_inner_smul_left, inner_sub_right]
      rw [real_inner_comm (w t) (x t), real_inner_comm u (x t)]
      ring
    rw [hin]
    nlinarith [h]
  -- the direction is no longer than the input
  have hlen : ∀ t, ‖g t‖ ^ 2 ≤ X ^ 2 := by
    intro t
    have he : |squash ⟪w t, x t⟫ - y t| ≤ 1 := by
      rw [abs_le]
      constructor <;> linarith [squash_pos ⟪w t, x t⟫, squash_lt_one ⟪w t, x t⟫, (hy t).1, (hy t).2]
    have hn : ‖g t‖ ≤ X := by
      rw [hg]
      simp only [norm_smul, Real.norm_eq_abs]
      calc |squash ⟪w t, x t⟫ - y t| * ‖x t‖ ≤ 1 * X := mul_le_mul he (hx t) (norm_nonneg _) zero_le_one
        _ = X := one_mul X
    exact pow_le_pow_left (norm_nonneg _) hn 2
  have hsum : ∑ t in range T, ‖g t‖ ^ 2 ≤ T * X ^ 2 := by
    calc ∑ t in range T, ‖g t‖ ^ 2 ≤ ∑ _t in range T, X ^ 2 := sum_le_sum fun t _ => hlen t
      _ = T * X ^ 2 := by simp
  calc ∑ t in range T, loss (y t) ⟪w t, x t⟫ - ∑ t in range T, loss (y t) ⟪u, x t⟫
      = ∑ t in range T, (loss (y t) ⟪w t, x t⟫ - loss (y t) ⟪u, x t⟫) := by rw [sum_sub_distrib]
    _ ≤ ∑ t in range T, ⟪g t, w t - u⟫ := sum_le_sum fun t _ => hterm t
    _ = (‖w 0 - u‖ ^ 2 - ‖w T - u‖ ^ 2) / (2 * η) + η / 2 * ∑ t in range T, ‖g t‖ ^ 2 := htel
    _ ≤ ‖w 0 - u‖ ^ 2 / (2 * η) + η * T * X ^ 2 / 2 := by
        have h2 : (‖w 0 - u‖ ^ 2 - ‖w T - u‖ ^ 2) / (2 * η) ≤ ‖w 0 - u‖ ^ 2 / (2 * η) := by
          apply div_le_div_of_nonneg_right _ (by positivity)
          nlinarith [sq_nonneg ‖w T - u‖]
        have h3 : η / 2 * ∑ t in range T, ‖g t‖ ^ 2 ≤ η / 2 * (T * X ^ 2) :=
          mul_le_mul_of_nonneg_left hsum (by positivity)
        nlinarith [h2, h3]

/-- **A joining unit is never far behind its best view.** When the inputs are the views' own estimates in
log odds, the fixed weights "all on view `i`" say exactly what view `i` says. So over any text the joining
unit's total loss exceeds that of any single view by at most the same bound. -/
theorem join_within_best_view {n : ℕ} (x : ℕ → EuclideanSpace ℝ (Fin n)) (y : ℕ → ℝ) (w : ℕ → EuclideanSpace ℝ (Fin n))
    (i : Fin n) {η X : ℝ} (hη : 0 < η) (hy : ∀ t, 0 ≤ y t ∧ y t ≤ 1) (hx : ∀ t, ‖x t‖ ≤ X)
    (hstep : ∀ t, w (t + 1) = w t - η • ((squash ⟪w t, x t⟫ - y t) • x t)) (T : ℕ) :
    ∑ t in range T, loss (y t) ⟪w t, x t⟫ - ∑ t in range T, loss (y t) (x t i)
      ≤ ‖w 0 - EuclideanSpace.single i (1 : ℝ)‖ ^ 2 / (2 * η) + η * T * X ^ 2 / 2 := by
  have h := unit_within_best_fixed_weights x y w (EuclideanSpace.single i (1 : ℝ)) hη hy hx hstep T
  simpa [EuclideanSpace.inner_single_left] using h

/-- With the step chosen for the length of the text, a unit that starts from nothing is within
`‖u‖ X √T` of any fixed weights `u`. -/
theorem bound_with_the_best_step {D X : ℝ} {T : ℕ} (hD : 0 < D) (hX : 0 < X) (hT : 0 < T) :
    D ^ 2 / (2 * (D / (X * Real.sqrt T))) + (D / (X * Real.sqrt T)) * T * X ^ 2 / 2 = D * X * Real.sqrt T := by
  have hsq : Real.sqrt T * Real.sqrt T = T := Real.mul_self_sqrt (by positivity)
  field_simp
  linear_combination (-2 * D ^ 2 * X ^ 2) * hsq

/-- The excess over the best fixed weights, shared among the answers, goes to nothing: for any margin
there is a length of text from which `D X √T / T` stays below it. -/
theorem excess_per_answer_vanishes {D X ε : ℝ} (hD : 0 ≤ D) (hX : 0 ≤ X) (hε : 0 < ε) :
    ∃ T₀ : ℕ, ∀ T : ℕ, T₀ ≤ T → 0 < T → D * X * Real.sqrt T / T ≤ ε := by
  obtain ⟨n, hn⟩ := exists_nat_gt ((D * X / ε) ^ 2)
  refine ⟨n, fun T hT hpos => ?_⟩
  have hTpos : (0 : ℝ) < T := by exact_mod_cast hpos
  have hs : 0 < Real.sqrt T := Real.sqrt_pos.mpr hTpos
  have hsq : Real.sqrt T * Real.sqrt T = T := Real.mul_self_sqrt hTpos.le
  have hbig : (D * X / ε) ^ 2 < T := lt_of_lt_of_le hn (by exact_mod_cast hT)
  have hroot : D * X / ε ≤ Real.sqrt T := by
    have h0 : 0 ≤ D * X / ε := by positivity
    calc D * X / ε = Real.sqrt ((D * X / ε) ^ 2) := (Real.sqrt_sq h0).symm
      _ ≤ Real.sqrt T := Real.sqrt_le_sqrt hbig.le
  have hDX : D * X ≤ ε * Real.sqrt T := by
    have := (div_le_iff₀ hε).mp hroot
    linarith
  rw [div_le_iff₀ hTpos]
  calc D * X * Real.sqrt T ≤ ε * Real.sqrt T * Real.sqrt T := mul_le_mul_of_nonneg_right hDX hs.le
    _ = ε * T := by rw [mul_assoc, hsq]

end IlmTheory.Mixer
