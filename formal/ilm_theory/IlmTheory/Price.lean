import Mathlib

/-!
# The price of a count

A counted view keeps, for each context, how often the answer to a question was yes and how often no, and
predicts the next answer from the two counts. What does it lose to a reader that knew the rate of every
context beforehand? This file answers for the plainest counted estimate, Laplace's rule: before each
answer, with `a` yes and `b` no counted, yes has probability `(a + 1) / (a + b + 2)`.

* `counted_closed`, `counted_eq`: the probability that counting gives a run of answers depends only on how
  many were yes and how many no: `k! m! / (k + m + 1)!`. The order of the answers does not matter
  (`counted_perm`).
* `price_of_a_count`: for every fixed rate, the probability that the rate gives the run is at most
  `n + 1` times the probability that counting gives it. In logarithms: a count loses at most `log (n + 1)`
  to the best rate in hindsight, over any run of `n` answers.
* `first_answer_costs_a_bit`: the first answer at a context has probability one half whatever it is. A
  view whose contexts are all new predicts nothing (`all_new_costs_a_bit_each`).
* `table_within_price`: over a table of contexts the loss to the best rates is at most the sum of
  `log (n_c + 1)` over the contexts `c`, and (`price_le_of_cells`) that sum is at most
  `C log (1 + n / C)` for `C` contexts and `n` answers: a view pays by the number of its contexts.
* `merged_price_le`: when contexts are merged by a code the price does not rise:
  `∏ (1 + ∑ n_c) ≤ ∏ (1 + n_c)`. `merged_rates_same`: rates that do not tell merged contexts apart give
  the answers the same probability in the fine table and in the merged one.
* `blurred_within`: together. A table whose contexts are merged by a code is within its own, smaller,
  price of the best rates that do not tell merged contexts apart.
* `counted_le_best_rate`: a count never beats hindsight: the probability counting gives a run is at
  most what the run's own rate gives it. So the price is a quantity between `0` and `log (n + 1)`.
* `exact_within_price_of_blurred`: the table that keeps a sign loses to the table that blurs it at most
  its own price, `∑ log (n_c + 1)` over its contexts.
* `blurred_within_gap_and_price`: the table that blurs the sign loses to the table that keeps it at
  most the smaller price of the merged table plus what the forgotten bits tell in hindsight.

So a sign blurred instead of dropped (`IlmTheory.Alike`) stands between two views in price as it does in
evidence: fewer contexts than the view that keeps the sign, hence a smaller price, and more than the view
that drops it, hence rates that can follow more of what the sign says.
-/

namespace IlmTheory.Price

open Finset BigOperators

/-- The probability that counting gives a run of answers, starting from `a` yes and `b` no already
counted: Laplace's rule, answer by answer. -/
noncomputable def counted : ℕ → ℕ → List Bool → ℝ
  | _, _, [] => 1
  | a, b, true :: l => ((a : ℝ) + 1) / ((a : ℝ) + b + 2) * counted (a + 1) b l
  | a, b, false :: l => ((b : ℝ) + 1) / ((a : ℝ) + b + 2) * counted a (b + 1) l

/-- The closed form, cleared of fractions. -/
theorem counted_closed (l : List Bool) : ∀ a b : ℕ,
    counted a b l * ((a.factorial : ℝ) * b.factorial * ((a + b + l.length + 1).factorial : ℝ))
      = ((a + l.count true).factorial : ℝ) * ((b + l.count false).factorial : ℝ)
          * ((a + b + 1).factorial : ℝ) := by
  induction l with
  | nil => intro a b; simp [counted]
  | cons x l ih =>
    intro a b
    cases x
    · -- a no
      have h := ih a (b + 1)
      have e1 : a + (b + 1) + l.length + 1 = a + b + (false :: l).length + 1 := by
        simp only [List.length_cons]; omega
      have e2 : a + (b + 1) + 1 = (a + b + 1) + 1 := by omega
      have e3 : b + (false :: l).count false = b + 1 + l.count false := by
        simp only [List.count_cons_self]; omega
      have e4 : (false :: l).count true = l.count true := by simp
      rw [e1, e2, Nat.factorial_succ (a + b + 1), Nat.factorial_succ b] at h
      rw [e3, e4]
      simp only [List.length_cons] at h ⊢
      push_cast at h ⊢
      have hpos : ((a : ℝ) + b + 2) ≠ 0 := by positivity
      simp only [counted]
      field_simp
      linear_combination h
    · -- a yes
      have h := ih (a + 1) b
      have e1 : a + 1 + b + l.length + 1 = a + b + (true :: l).length + 1 := by
        simp only [List.length_cons]; omega
      have e2 : a + 1 + b + 1 = (a + b + 1) + 1 := by omega
      have e3 : a + (true :: l).count true = a + 1 + l.count true := by
        simp only [List.count_cons_self]; omega
      have e4 : (true :: l).count false = l.count false := by simp
      rw [e1, e2, Nat.factorial_succ (a + b + 1), Nat.factorial_succ a] at h
      rw [e3, e4]
      simp only [List.length_cons] at h ⊢
      push_cast at h ⊢
      have hpos : ((a : ℝ) + b + 2) ≠ 0 := by positivity
      simp only [counted]
      field_simp
      linear_combination h

/-- From nothing counted: `k! m! / (k + m + 1)!`. -/
theorem counted_eq (l : List Bool) :
    counted 0 0 l = ((l.count true).factorial : ℝ) * ((l.count false).factorial : ℝ)
      / ((l.length + 1).factorial : ℝ) := by
  have h := counted_closed l 0 0
  simp only [Nat.factorial_zero, Nat.cast_one, one_mul, zero_add, Nat.factorial_one, mul_one] at h
  rw [eq_div_iff (by positivity)]
  exact h

/-- A run of answers is yes or no at every place. -/
theorem count_true_add_count_false (l : List Bool) : l.count true + l.count false = l.length := by
  induction l with
  | nil => simp
  | cons x l ih => cases x <;> simp <;> omega

/-- The order of the answers does not matter to a count. -/
theorem counted_perm {l l' : List Bool} (h : l.Perm l') : counted 0 0 l = counted 0 0 l' := by
  rw [counted_eq, counted_eq, h.count_eq true, h.count_eq false, h.length_eq]

/-- A count gives every run a positive probability. -/
theorem counted_pos (l : List Bool) : 0 < counted 0 0 l := by
  rw [counted_eq]; positivity

/-- One term of the binomial expansion is at most the whole. -/
theorem choose_mul_rate_le_one (θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) (k m : ℕ) :
    ((k + m).choose k : ℝ) * (θ ^ k * (1 - θ) ^ m) ≤ 1 := by
  have hsum := add_pow θ (1 - θ) (k + m)
  have hone : (θ + (1 - θ)) ^ (k + m) = 1 := by simp
  rw [hone] at hsum
  have hterm : θ ^ k * (1 - θ) ^ (k + m - k) * ((k + m).choose k : ℝ)
      ≤ ∑ j in range (k + m + 1), θ ^ j * (1 - θ) ^ (k + m - j) * ((k + m).choose j : ℝ) :=
    Finset.single_le_sum
      (f := fun j => θ ^ j * (1 - θ) ^ (k + m - j) * ((k + m).choose j : ℝ))
      (fun j _ => by have : 0 ≤ 1 - θ := by linarith
                     positivity)
      (Finset.mem_range.mpr (by omega))
  rw [← hsum, Nat.add_sub_cancel_left] at hterm
  linarith

/-- **The price of a count.** Whatever fixed rate is named afterwards, the probability it gives a run of
`n` answers is at most `n + 1` times the probability counting gave it. -/
theorem price_of_a_count (l : List Bool) (θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) :
    θ ^ l.count true * (1 - θ) ^ l.count false ≤ ((l.length : ℝ) + 1) * counted 0 0 l := by
  set k := l.count true with hk
  set m := l.count false with hm
  have hlen : l.length = k + m := (count_true_add_count_false l).symm
  have hch := choose_mul_rate_le_one θ h0 h1 k m
  have hnat : (k + m).choose k * k.factorial * m.factorial = (k + m).factorial := by
    rw [Nat.choose_symm_add]; exact Nat.add_choose_mul_factorial_mul_factorial k m
  have hfac : (((k + m).choose k : ℕ) : ℝ) * (k.factorial : ℝ) * (m.factorial : ℝ)
      = ((k + m).factorial : ℝ) := by
    exact_mod_cast hnat
  rw [counted_eq, ← hk, ← hm, hlen, Nat.factorial_succ]
  push_cast
  have hc : (0 : ℝ) < ((k + m).choose k : ℝ) := by
    exact_mod_cast Nat.choose_pos (Nat.le_add_right k m)
  have key : ((k : ℝ) + m + 1) * ((k.factorial : ℝ) * (m.factorial : ℝ)
      / (((k : ℝ) + m + 1) * ((k + m).factorial : ℝ))) = 1 / ((k + m).choose k : ℝ) := by
    field_simp
    nlinarith [hfac]
  rw [key, le_div_iff₀ hc]
  linarith

/-- In logarithms: over any run of `n` answers a count loses at most `log (n + 1)` to any fixed rate
that gives the run positive probability. -/
theorem price_of_a_count_log (l : List Bool) (θ : ℝ) (h0 : 0 ≤ θ) (h1 : θ ≤ 1)
    (hpos : 0 < θ ^ l.count true * (1 - θ) ^ l.count false) :
    -Real.log (counted 0 0 l)
      ≤ -Real.log (θ ^ l.count true * (1 - θ) ^ l.count false) + Real.log ((l.length : ℝ) + 1) := by
  have h := price_of_a_count l θ h0 h1
  have hc := counted_pos l
  have hn : (0 : ℝ) < (l.length : ℝ) + 1 := by positivity
  have := Real.log_le_log hpos h
  rw [Real.log_mul hn.ne' hc.ne'] at this
  linarith

/-- The first answer at a context costs one bit, whatever it is. -/
theorem first_answer_costs_a_bit (x : Bool) : counted 0 0 [x] = 1 / 2 := by
  cases x <;> simp [counted]

/-- A view whose contexts were each met at most once gives every answer one half: it has told nothing. -/
theorem all_new_costs_a_bit_each {ι : Type*} [Fintype ι] (ans : ι → List Bool)
    (h : ∀ c, (ans c).length = 1) : ∏ c, counted 0 0 (ans c) = (1 / 2 : ℝ) ^ Fintype.card ι := by
  have : ∀ c, counted 0 0 (ans c) = 1 / 2 := by
    intro c
    obtain ⟨x, hx⟩ := List.length_eq_one.mp (h c)
    rw [hx]; exact first_answer_costs_a_bit x
  simp [this, Finset.prod_const, Finset.card_univ]

/-! ### A count never beats the best rate in hindsight -/

/-- A term of the expansion of `(k + m) ^ (k + m)`. -/
def term (k m j : ℕ) : ℕ := k ^ j * m ^ (k + m - j) * (k + m).choose j

theorem term_step_up (k m j : ℕ) (hj : j < k) : term k m j ≤ term k m (j + 1) := by
  unfold term
  have hsplit : k + m - j = (k + m - (j + 1)) + 1 := by omega
  have hch := Nat.choose_succ_right_eq (k + m) j
  have key : m * (k + m).choose j ≤ k * (k + m).choose (j + 1) := by
    have h2 : m * (k + m).choose j * (j + 1) ≤ k * (k + m).choose (j + 1) * (j + 1) := by
      have hin : m * (j + 1) ≤ k * (k + m - j) := by
        have h3 : m + 1 ≤ k + m - j := by omega
        calc m * (j + 1) ≤ m * k := Nat.mul_le_mul_left _ (by omega)
          _ ≤ k * (m + 1) := by nlinarith
          _ ≤ k * (k + m - j) := Nat.mul_le_mul_left _ h3
      calc m * (k + m).choose j * (j + 1) = (k + m).choose j * (m * (j + 1)) := by ring
        _ ≤ (k + m).choose j * (k * (k + m - j)) := Nat.mul_le_mul_left _ hin
        _ = k * ((k + m).choose j * (k + m - j)) := by ring
        _ = k * ((k + m).choose (j + 1) * (j + 1)) := by rw [hch]
        _ = k * (k + m).choose (j + 1) * (j + 1) := by ring
    exact Nat.le_of_mul_le_mul_right h2 (Nat.succ_pos j)
  calc k ^ j * m ^ (k + m - j) * (k + m).choose j
      = k ^ j * m ^ (k + m - (j + 1)) * (m * (k + m).choose j) := by rw [hsplit, pow_succ]; ring
    _ ≤ k ^ j * m ^ (k + m - (j + 1)) * (k * (k + m).choose (j + 1)) := Nat.mul_le_mul_left _ key
    _ = k ^ (j + 1) * m ^ (k + m - (j + 1)) * (k + m).choose (j + 1) := by rw [pow_succ]; ring

theorem term_step_down (k m j : ℕ) (hk : k ≤ j) (hj : j < k + m) :
    term k m (j + 1) ≤ term k m j := by
  unfold term
  have hsplit : k + m - j = (k + m - (j + 1)) + 1 := by omega
  have hch := Nat.choose_succ_right_eq (k + m) j
  have key : k * (k + m).choose (j + 1) ≤ m * (k + m).choose j := by
    have h2 : k * (k + m).choose (j + 1) * (j + 1) ≤ m * (k + m).choose j * (j + 1) := by
      have hin : k * (k + m - j) ≤ m * (j + 1) := by
        have h3 : k + m - j ≤ m := by omega
        calc k * (k + m - j) ≤ k * m := Nat.mul_le_mul_left _ h3
          _ ≤ m * (j + 1) := by nlinarith
      calc k * (k + m).choose (j + 1) * (j + 1) = k * ((k + m).choose (j + 1) * (j + 1)) := by ring
        _ = k * ((k + m).choose j * (k + m - j)) := by rw [hch]
        _ = (k + m).choose j * (k * (k + m - j)) := by ring
        _ ≤ (k + m).choose j * (m * (j + 1)) := Nat.mul_le_mul_left _ hin
        _ = m * (k + m).choose j * (j + 1) := by ring
    exact Nat.le_of_mul_le_mul_right h2 (Nat.succ_pos j)
  calc k ^ (j + 1) * m ^ (k + m - (j + 1)) * (k + m).choose (j + 1)
      = k ^ j * m ^ (k + m - (j + 1)) * (k * (k + m).choose (j + 1)) := by rw [pow_succ]; ring
    _ ≤ k ^ j * m ^ (k + m - (j + 1)) * (m * (k + m).choose j) := Nat.mul_le_mul_left _ key
    _ = k ^ j * m ^ (k + m - j) * (k + m).choose j := by rw [hsplit, pow_succ]; ring

/-- The term at `k` is the largest. -/
theorem term_le_mode (k m j : ℕ) (hj : j ≤ k + m) : term k m j ≤ term k m k := by
  rcases le_total j k with h | h
  · have down : ∀ d, d ≤ k → term k m (k - d) ≤ term k m k := by
      intro d
      induction d with
      | zero => intro _; simp
      | succ d ih =>
        intro hd
        have h1 := term_step_up k m (k - (d + 1)) (by omega)
        have e : k - (d + 1) + 1 = k - d := by omega
        rw [e] at h1
        exact h1.trans (ih (by omega))
    have := down (k - j) (by omega)
    rwa [Nat.sub_sub_self h] at this
  · have up : ∀ d, k + d ≤ k + m → term k m (k + d) ≤ term k m k := by
      intro d
      induction d with
      | zero => intro _; simp
      | succ d ih =>
        intro hd
        have h1 := term_step_down k m (k + d) (by omega) (by omega)
        exact h1.trans (ih (by omega))
    have := up (j - k) (by omega)
    rwa [Nat.add_sub_cancel' h] at this

/-- The largest term is at least the mean term. -/
theorem pow_le_mode (k m : ℕ) : (k + m) ^ (k + m) ≤ (k + m + 1) * term k m k := by
  have h := add_pow k m (k + m)
  simp only [Nat.cast_id] at h
  rw [h]
  calc ∑ j in range (k + m + 1), k ^ j * m ^ (k + m - j) * (k + m).choose j
      ≤ ∑ _j in range (k + m + 1), term k m k :=
        Finset.sum_le_sum fun j hj => term_le_mode k m j (by have := Finset.mem_range.mp hj; omega)
    _ = (k + m + 1) * term k m k := by rw [Finset.sum_const, Finset.card_range, smul_eq_mul]

/-- **A count never beats hindsight.** The probability counting gives a run is at most the probability
given by the rate at which yes occurred in the run, the best fixed rate there is for it. -/
theorem counted_le_best_rate (l : List Bool) (hl : 0 < l.length) :
    counted 0 0 l ≤ ((l.count true : ℝ) / l.length) ^ l.count true
      * ((l.count false : ℝ) / l.length) ^ l.count false := by
  set k := l.count true with hk
  set m := l.count false with hm
  have hlen : l.length = k + m := (count_true_add_count_false l).symm
  have hmode := pow_le_mode k m
  unfold term at hmode
  rw [Nat.add_sub_cancel_left] at hmode
  have hmodeR : ((k : ℝ) + m) ^ (k + m)
      ≤ ((k : ℝ) + m + 1) * ((k : ℝ) ^ k * (m : ℝ) ^ m * ((k + m).choose k : ℝ)) := by
    exact_mod_cast hmode
  have hnat : (k + m).choose k * k.factorial * m.factorial = (k + m).factorial := by
    rw [Nat.choose_symm_add]; exact Nat.add_choose_mul_factorial_mul_factorial k m
  have hfac : (((k + m).choose k : ℕ) : ℝ) * (k.factorial : ℝ) * (m.factorial : ℝ)
      = ((k + m).factorial : ℝ) := by
    exact_mod_cast hnat
  have hn : (0 : ℝ) < (k : ℝ) + m := by
    have : 0 < k + m := hlen ▸ hl
    exact_mod_cast this
  rw [counted_eq, ← hk, ← hm, hlen, Nat.factorial_succ]
  push_cast
  rw [div_pow, div_pow, div_mul_div_comm, ← pow_add, div_le_div_iff (by positivity) (by positivity)]
  calc (k.factorial : ℝ) * (m.factorial : ℝ) * ((k : ℝ) + m) ^ (k + m)
      ≤ (k.factorial : ℝ) * (m.factorial : ℝ)
          * (((k : ℝ) + m + 1) * ((k : ℝ) ^ k * (m : ℝ) ^ m * ((k + m).choose k : ℝ))) :=
        mul_le_mul_of_nonneg_left hmodeR (by positivity)
    _ = (k : ℝ) ^ k * (m : ℝ) ^ m * (((k : ℝ) + m + 1)
          * (((k + m).choose k : ℝ) * (k.factorial : ℝ) * (m.factorial : ℝ))) := by ring
    _ = (k : ℝ) ^ k * (m : ℝ) ^ m * (((k : ℝ) + m + 1) * ((k + m).factorial : ℝ)) := by rw [hfac]

/-- Every run has a rate that gives it at least the probability counting gave it. -/
theorem counted_le_some_rate (l : List Bool) :
    ∃ θ : ℝ, 0 ≤ θ ∧ θ ≤ 1 ∧ counted 0 0 l ≤ θ ^ l.count true * (1 - θ) ^ l.count false := by
  rcases Nat.eq_zero_or_pos l.length with h | h
  · have : l = [] := List.length_eq_zero.mp h
    subst this
    exact ⟨0, le_refl _, zero_le_one, by simp [counted]⟩
  · have hlen := count_true_add_count_false l
    have hn : (0 : ℝ) < (l.length : ℝ) := by exact_mod_cast h
    have hsum : (l.count true : ℝ) + (l.count false : ℝ) = (l.length : ℝ) := by exact_mod_cast hlen
    refine ⟨(l.count true : ℝ) / l.length, by positivity, ?_, ?_⟩
    · rw [div_le_one hn]; have : (0 : ℝ) ≤ (l.count false : ℝ) := by positivity
      linarith
    · have e : 1 - (l.count true : ℝ) / l.length = (l.count false : ℝ) / l.length := by
        field_simp; linarith
      rw [e]; exact counted_le_best_rate l h

section Table

variable {ι : Type*} [Fintype ι]

/-- **A table of counts is within its price of the best rates.** For every assignment of a rate to each
context, the probability the rates give all the answers is at most the product of `n_c + 1` times the
probability the counts gave them. -/
theorem table_within_price (ans : ι → List Bool) (θ : ι → ℝ) (h0 : ∀ c, 0 ≤ θ c)
    (h1 : ∀ c, θ c ≤ 1) :
    ∏ c, (θ c ^ (ans c).count true * (1 - θ c) ^ (ans c).count false)
      ≤ (∏ c, (((ans c).length : ℝ) + 1)) * ∏ c, counted 0 0 (ans c) := by
  rw [← Finset.prod_mul_distrib]
  refine Finset.prod_le_prod (fun c _ => ?_) (fun c _ => price_of_a_count (ans c) (θ c) (h0 c) (h1 c))
  have : 0 ≤ 1 - θ c := by linarith [h1 c]
  have := h0 c
  positivity

/-- The price of a table in logarithms is at most `C log (1 + n / C)` for `C` contexts that were asked
`n` questions between them: it is paid by the context, and each context's share falls as it is met. -/
theorem price_le_of_cells [Nonempty ι] (n : ι → ℝ) (hn : ∀ c, 0 ≤ n c) :
    ∑ c, Real.log (n c + 1)
      ≤ (Fintype.card ι : ℝ) * Real.log (1 + (∑ c, n c) / (Fintype.card ι : ℝ)) := by
  have hC : (0 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos
  have hconc := strictConcaveOn_log_Ioi.concaveOn
  have hj := hconc.le_map_sum (t := Finset.univ) (w := fun _ : ι => 1 / (Fintype.card ι : ℝ))
    (p := fun c => n c + 1) (fun c _ => by positivity)
    (by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp)
    (fun c _ => by simp only [Set.mem_Ioi]; linarith [hn c])
  simp only [smul_eq_mul] at hj
  have e1 : ∑ c : ι, 1 / (Fintype.card ι : ℝ) * Real.log (n c + 1)
      = (∑ c, Real.log (n c + 1)) / (Fintype.card ι : ℝ) := by
    rw [Finset.sum_div]; exact Finset.sum_congr rfl fun c _ => by ring
  have e2 : ∑ c : ι, 1 / (Fintype.card ι : ℝ) * (n c + 1)
      = 1 + (∑ c, n c) / (Fintype.card ι : ℝ) := by
    rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_one]
    field_simp
    ring
  rw [e1, e2, div_le_iff₀ hC] at hj
  linarith

end Table

/-- One and a sum of non-negative numbers are at most the product of one and each. -/
theorem one_add_sum_le_prod {ι : Type*} (s : Finset ι) (n : ι → ℝ) (hn : ∀ c, 0 ≤ n c) :
    1 + ∑ c in s, n c ≤ ∏ c in s, (1 + n c) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.prod_insert ha]
    have h1 := hn a
    have hs : 0 ≤ ∑ c in s, n c := Finset.sum_nonneg fun c _ => hn c
    nlinarith [ih, h1, hs]

section Merge

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ]

set_option linter.unusedSectionVars false

/-- **Merging contexts does not raise the price.** For a code `g` of the contexts, the price of the
table of merged contexts is at most the price of the table it was merged from. -/
theorem merged_price_le (g : ι → κ) (n : ι → ℝ) (hn : ∀ c, 0 ≤ n c) :
    ∏ j, (1 + ∑ c in Finset.univ.filter (fun c => g c = j), n c) ≤ ∏ c, (1 + n c) := by
  classical
  rw [← Finset.prod_fiberwise (s := Finset.univ) (g := g) (f := fun c => 1 + n c)]
  refine Finset.prod_le_prod (fun j _ => ?_) (fun j _ => one_add_sum_le_prod _ n hn)
  have : 0 ≤ ∑ c in Finset.univ.filter (fun c => g c = j), n c := Finset.sum_nonneg fun c _ => hn c
  linarith

/-- Rates that do not tell merged contexts apart give the answers the same probability whether the
answers are kept by context or by merged context. -/
theorem merged_rates_same (g : ι → κ) (k m : ι → ℕ) (ρ : κ → ℝ) :
    ∏ c, (ρ (g c) ^ k c * (1 - ρ (g c)) ^ m c)
      = ∏ j, (ρ j ^ (∑ c in Finset.univ.filter (fun c => g c = j), k c)
          * (1 - ρ j) ^ (∑ c in Finset.univ.filter (fun c => g c = j), m c)) := by
  classical
  rw [← Finset.prod_fiberwise (s := Finset.univ) (g := g)
    (f := fun c => ρ (g c) ^ k c * (1 - ρ (g c)) ^ m c)]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [← Finset.prod_pow_eq_pow_sum, ← Finset.prod_pow_eq_pow_sum, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun c hc => ?_
  rw [(Finset.mem_filter.mp hc).2]

/-- **A blurred table is within its own price of the rates it can express.** Let the answers be kept by
merged context (`ans j` for the merged context `j`), as a view does that knows a sign only by its code.
For every assignment of rates to merged contexts, the probability the rates give the answers is at most
the merged table's price times the probability its counts gave them. With `merged_price_le` the price is
at most that of the table that keeps the sign; with `merged_rates_same` the rates are exactly those of
the fine table that do not use what the code forgets. -/
theorem blurred_within (ans : κ → List Bool) (ρ : κ → ℝ) (h0 : ∀ j, 0 ≤ ρ j) (h1 : ∀ j, ρ j ≤ 1) :
    ∏ j, (ρ j ^ (ans j).count true * (1 - ρ j) ^ (ans j).count false)
      ≤ (∏ j, (((ans j).length : ℝ) + 1)) * ∏ j, counted 0 0 (ans j) :=
  table_within_price ans ρ h0 h1

/-- **The view that keeps the sign is within its own price of the view that blurs it.** Let the
merged table hold, in each merged context, the answers of the contexts merged into it. Then the
probability the merged counts gave the answers is at most the fine table's price times the probability
the fine counts gave them: keeping the sign can cost at most `∑ log (n_c + 1)`, and it costs that when
its contexts are new. -/
theorem exact_within_price_of_blurred (g : ι → κ) (ans : ι → List Bool) (mans : κ → List Bool)
    (ht : ∀ j, (mans j).count true = ∑ c in Finset.univ.filter (fun c => g c = j), (ans c).count true)
    (hf : ∀ j, (mans j).count false
      = ∑ c in Finset.univ.filter (fun c => g c = j), (ans c).count false) :
    ∏ j, counted 0 0 (mans j)
      ≤ (∏ c, (((ans c).length : ℝ) + 1)) * ∏ c, counted 0 0 (ans c) := by
  choose ρ h0 h1 hρ using fun j => counted_le_some_rate (mans j)
  calc ∏ j, counted 0 0 (mans j)
      ≤ ∏ j, (ρ j ^ (mans j).count true * (1 - ρ j) ^ (mans j).count false) :=
        Finset.prod_le_prod (fun j _ => (counted_pos _).le) (fun j _ => hρ j)
    _ = ∏ j, (ρ j ^ (∑ c in Finset.univ.filter (fun c => g c = j), (ans c).count true)
          * (1 - ρ j) ^ (∑ c in Finset.univ.filter (fun c => g c = j), (ans c).count false)) :=
        Finset.prod_congr rfl fun j _ => by rw [ht j, hf j]
    _ = ∏ c, (ρ (g c) ^ (ans c).count true * (1 - ρ (g c)) ^ (ans c).count false) :=
        (merged_rates_same g (fun c => (ans c).count true) (fun c => (ans c).count false) ρ).symm
    _ ≤ (∏ c, (((ans c).length : ℝ) + 1)) * ∏ c, counted 0 0 (ans c) :=
        table_within_price ans (fun c => ρ (g c)) (fun c => h0 (g c)) (fun c => h1 (g c))

/-- **The view that blurs the sign is within its own, smaller, price and what the forgotten bits tell.**
There are rates `θ` for the fine contexts such that for every assignment `ρ` of rates to merged contexts:
(probability by the fine counts) × (probability by `ρ`) ≤ (probability by `θ`) × (merged price) ×
(probability by the merged counts). In logarithms, the blurred view loses to the exact one at most the
merged price plus how much better the fine rates fit the answers than rates that do not use what the code
forgets. -/
theorem blurred_within_gap_and_price (g : ι → κ) (ans : ι → List Bool) (mans : κ → List Bool)
    (ht : ∀ j, (mans j).count true = ∑ c in Finset.univ.filter (fun c => g c = j), (ans c).count true)
    (hf : ∀ j, (mans j).count false
      = ∑ c in Finset.univ.filter (fun c => g c = j), (ans c).count false) :
    ∃ θ : ι → ℝ, (∀ c, 0 ≤ θ c) ∧ (∀ c, θ c ≤ 1) ∧ ∀ ρ : κ → ℝ, (∀ j, 0 ≤ ρ j) → (∀ j, ρ j ≤ 1) →
      (∏ c, counted 0 0 (ans c))
          * ∏ c, (ρ (g c) ^ (ans c).count true * (1 - ρ (g c)) ^ (ans c).count false)
        ≤ (∏ c, (θ c ^ (ans c).count true * (1 - θ c) ^ (ans c).count false))
          * ((∏ j, (((mans j).length : ℝ) + 1)) * ∏ j, counted 0 0 (mans j)) := by
  choose θ h0 h1 hθ using fun c => counted_le_some_rate (ans c)
  refine ⟨θ, h0, h1, fun ρ r0 r1 => ?_⟩
  have hfine : ∏ c, counted 0 0 (ans c)
      ≤ ∏ c, (θ c ^ (ans c).count true * (1 - θ c) ^ (ans c).count false) :=
    Finset.prod_le_prod (fun c _ => (counted_pos _).le) (fun c _ => hθ c)
  have hcoarse : ∏ c, (ρ (g c) ^ (ans c).count true * (1 - ρ (g c)) ^ (ans c).count false)
      ≤ (∏ j, (((mans j).length : ℝ) + 1)) * ∏ j, counted 0 0 (mans j) := by
    rw [merged_rates_same g (fun c => (ans c).count true) (fun c => (ans c).count false) ρ]
    have := table_within_price mans ρ r0 r1
    calc ∏ j, (ρ j ^ (∑ c in Finset.univ.filter (fun c => g c = j), (ans c).count true)
          * (1 - ρ j) ^ (∑ c in Finset.univ.filter (fun c => g c = j), (ans c).count false))
        = ∏ j, (ρ j ^ (mans j).count true * (1 - ρ j) ^ (mans j).count false) :=
          Finset.prod_congr rfl fun j _ => by rw [ht j, hf j]
      _ ≤ _ := this
  have hnn : 0 ≤ ∏ c, (ρ (g c) ^ (ans c).count true * (1 - ρ (g c)) ^ (ans c).count false) :=
    Finset.prod_nonneg fun c _ => by
      have : 0 ≤ 1 - ρ (g c) := by linarith [r1 (g c)]
      have := r0 (g c)
      positivity
  have hθnn : 0 ≤ ∏ c, (θ c ^ (ans c).count true * (1 - θ c) ^ (ans c).count false) :=
    (Finset.prod_nonneg fun c _ => (counted_pos _).le).trans hfine
  exact mul_le_mul hfine hcoarse hnn hθnn

end Merge

end IlmTheory.Price
