import Mathlib

/-!
# When a copied span ends: what partially aligned clauses teach, and what they cannot

A question from the workstation (3 December 2026). A writer builds the opening of a clause by copying glyphs
from the page one at a time, and after each has to decide whether to stop. Trained on the pages whose answer
its edits reproduce exactly, it wrote "The left" where the page supports "The band left": the span ended one
glyph early. Most training answers are only partly aligned with their page. What can be learned from them
about where a span ends, and what tells "remove the referent" from "preserve it" when the two openings begin
with the same glyphs?

1. A rule that reads only the ink copied so far gives two openings with the same first glyphs the same chance
   of stopping (`same_ink_same_rate`). Over a page that should stop there and a page that should go on, the
   product of its two right decisions is at most a quarter (`blind_twin_quarter`), two bits together
   (`blind_twin_two_bits`); a rule that reads what would be copied next can be right on both
   (`sighted_twin_right`).

2. Stopping chances make a distribution over lengths (`lengths_sum`). A referent `r` glyphs into the span is
   kept exactly when copying goes on through `r` decisions, so a floor on the stopping chance bounds how often
   it is kept, geometrically (`referent_kept_le`), and a ceiling keeps it (`referent_kept_ge`,
   `referent_kept_ge_linear`).

3. Counting. At a decision the pages are of three kinds: the ink shows a stop (`d`), the ink shows that copying
   went on (`m`), or the answer departs from the page there and the ink shows neither (`u`). The rate `d / (d+m)`
   is the best fit to what is shown (`shown_rate_best`). Dropping every page that is not reproduced exactly
   can only raise it (`complete_case_ge`), and so can counting the unknown pages as stops
   (`counted_as_stop_ge`). Whatever the unknown pages would have shown, the full rate lies between
   `d / (d+m+u)` and `(d+u) / (d+m+u)` (`rate_bounds`), both ends are possible (`bounds_attained`), and the
   width of that interval is the unknown share (`bounds_width`). Where no page shows copying going on, every
   fit to the ink says "always stop" (`never_shown_going_on`, `no_continuation_rate_one`) while the truth may
   be as low as `d / (d+u)`.

4. Selection. If each copied glyph survives the reviser's rewording with chance at most `ρ`, the exactly
   reproduced pages hold long spans less often than short ones (`tail_survives_le`), and the three rates are
   ordered: true ≤ shown ≤ exact-pages-only (`true_le_shown_le_complete`), the shown rate within a factor
   `1 / ρ` of the truth (`shown_le_inv`).

5. Routes. If going on explains the answer with chance `A` and stopping with chance `B`, the likelihood is
   `(1-q) A + q B`: it falls with the stopping chance exactly when `B < A` (`lik_strictAnti`), does not depend
   on it when `A = B` (`no_signal_iff`), and its whole range is `A - B` (`lik_range`); its logarithm moves by
   `(B - A) / likelihood` (`log_lik_hasDerivAt`). An answer that holds the referent and that only copying can
   write asks for going on with full force (`only_copy_writes_referent`); a second route that writes the same
   glyph as well takes the signal away. Over a page that keeps the referent and a page that drops it, one
   stopping chance earns at most a quarter of what two can (`blind_twin_likelihood`).

6. Borrowing from openings that were not copied. A rate pooled over copied and uncopied openings of one class
   lies between the two (`pooled_between`) and is the copied openings' own rate exactly when the two agree
   (`pooled_eq_of_same_rate`).
-/

open Finset BigOperators

namespace IlmTheory.SpanEnd

/-! ### 1. The ink already copied does not hold the decision -/

/-- A rule that reads only the ink copied so far gives two openings with the same first `j` glyphs the same
chance of stopping after them. -/
theorem same_ink_same_rate {ι : Type*} (rule : List ι → ℝ) (a b : List ι) (j : ℕ)
    (h : a.take j = b.take j) : rule (a.take j) = rule (b.take j) := by
  rw [h]

/-- One stopping chance for a page that should stop and a page that should go on: the product of the two right
decisions is at most a quarter. -/
theorem blind_twin_quarter (q : ℝ) : q * (1 - q) ≤ 1 / 4 := by
  nlinarith [sq_nonneg (q - 1 / 2)]

/-- In nats: the two decisions cost such a rule at least `2 log 2` together, one bit each. -/
theorem blind_twin_two_bits (q : ℝ) (h0 : 0 < q) (h1 : q < 1) :
    2 * Real.log 2 ≤ -Real.log q - Real.log (1 - q) := by
  have hpos : 0 < q * (1 - q) := mul_pos h0 (by linarith)
  have hle : Real.log (q * (1 - q)) ≤ Real.log (1 / 4) :=
    Real.log_le_log hpos (blind_twin_quarter q)
  have hmul : Real.log (q * (1 - q)) = Real.log q + Real.log (1 - q) :=
    Real.log_mul h0.ne' (by linarith : (1 - q) ≠ 0)
  have h4 : Real.log (1 / 4 : ℝ) = -(2 * Real.log 2) := by
    have : (1 / 4 : ℝ) = (2 ^ 2)⁻¹ := by norm_num
    rw [this, Real.log_inv, Real.log_pow]
    norm_num
  linarith

/-- A rule that reads what would be copied next can be right on both pages. -/
theorem sighted_twin_right : ∃ rule : Bool → ℝ, rule true * (1 - rule false) = 1 :=
  ⟨fun b => if b then 1 else 0, by simp⟩

/-! ### 2. Stopping chances, lengths, and the referent -/

/-- The chance that copying goes on through the first `j` decisions. -/
def goesOn (h : ℕ → ℝ) (j : ℕ) : ℝ := ∏ i in range j, (1 - h i)

/-- The chance that the span ends at the `j`-th decision. -/
def endsAt (h : ℕ → ℝ) (j : ℕ) : ℝ := goesOn h j * h j

theorem goesOn_zero (h : ℕ → ℝ) : goesOn h 0 = 1 := by simp [goesOn]

theorem goesOn_succ (h : ℕ → ℝ) (j : ℕ) : goesOn h (j + 1) = goesOn h j * (1 - h j) := by
  simp [goesOn, prod_range_succ]

/-- At each decision the span either ends or goes on. -/
theorem endsAt_add_goesOn (h : ℕ → ℝ) (j : ℕ) : endsAt h j + goesOn h (j + 1) = goesOn h j := by
  rw [goesOn_succ, endsAt]; ring

/-- Stopping chances make a distribution over lengths: the spans that ended within `n` decisions and those
still going on share out one. -/
theorem lengths_sum (h : ℕ → ℝ) (n : ℕ) : ∑ j in range n, endsAt h j + goesOn h n = 1 := by
  induction n with
  | zero => simp [goesOn_zero]
  | succ n ih =>
    rw [sum_range_succ, add_assoc, endsAt_add_goesOn]
    exact ih

theorem goesOn_nonneg (h : ℕ → ℝ) (j : ℕ) (h1 : ∀ i < j, h i ≤ 1) : 0 ≤ goesOn h j := by
  apply prod_nonneg
  intro i hi
  have := h1 i (mem_range.mp hi)
  linarith

/-- A referent `r` glyphs into the span is kept when copying goes on through `r` decisions. If every one of
them stops with chance at least `η`, it is kept at most `(1 - η) ^ r` of the time. -/
theorem referent_kept_le (h : ℕ → ℝ) (η : ℝ) (r : ℕ) (hη : ∀ i < r, η ≤ h i) (h1 : ∀ i < r, h i ≤ 1) :
    goesOn h r ≤ (1 - η) ^ r := by
  unfold goesOn
  calc ∏ i in range r, (1 - h i) ≤ ∏ _i in range r, (1 - η) := by
        apply prod_le_prod
        · intro i hi
          have := h1 i (mem_range.mp hi)
          linarith
        · intro i hi
          have := hη i (mem_range.mp hi)
          linarith
    _ = (1 - η) ^ r := by simp

/-- If every one of them stops with chance at most `η`, it is kept at least `(1 - η) ^ r` of the time. -/
theorem referent_kept_ge (h : ℕ → ℝ) (η : ℝ) (r : ℕ) (hη : ∀ i < r, h i ≤ η) (hη1 : η ≤ 1) :
    (1 - η) ^ r ≤ goesOn h r := by
  unfold goesOn
  calc (1 - η) ^ r = ∏ _i in range r, (1 - η) := by simp
    _ ≤ ∏ i in range r, (1 - h i) := by
        apply prod_le_prod
        · intro i _
          linarith
        · intro i hi
          have := hη i (mem_range.mp hi)
          linarith

/-- And so at least `1 - r η`. -/
theorem referent_kept_ge_linear (h : ℕ → ℝ) (η : ℝ) (r : ℕ) (hη : ∀ i < r, h i ≤ η)
    (hη1 : η ≤ 1) : 1 - r * η ≤ goesOn h r := by
  have hb : 1 + (r : ℝ) * (-η) ≤ (1 + -η) ^ r := one_add_mul_le_pow (by linarith) r
  have := referent_kept_ge h η r hη hη1
  have e : (1 + -η) = 1 - η := by ring
  rw [e] at hb
  linarith

/-! ### 3. Counting what the ink shows -/

/-- The rate `d / (d + m)` fits what is shown best: `d` stops and `m` continuations are likeliest under it. -/
theorem shown_rate_best (d m q : ℝ) (hd : 0 < d) (hm : 0 < m) (hq0 : 0 < q) (hq1 : q < 1) :
    d * Real.log q + m * Real.log (1 - q)
      ≤ d * Real.log (d / (d + m)) + m * Real.log (m / (d + m)) := by
  have hs : 0 < d + m := by linarith
  have hp : 0 < d / (d + m) := div_pos hd hs
  have hr : 0 < m / (d + m) := div_pos hm hs
  have hq' : 0 < 1 - q := by linarith
  have h1 : Real.log (q / (d / (d + m))) ≤ q / (d / (d + m)) - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hq0 hp)
  have h2 : Real.log ((1 - q) / (m / (d + m))) ≤ (1 - q) / (m / (d + m)) - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hq' hr)
  rw [Real.log_div hq0.ne' hp.ne'] at h1
  rw [Real.log_div hq'.ne' hr.ne'] at h2
  have e1 : d * (q / (d / (d + m)) - 1) = q * (d + m) - d := by
    field_simp
  have e2 : m * ((1 - q) / (m / (d + m)) - 1) = (1 - q) * (d + m) - m := by
    field_simp
  have g1 := mul_le_mul_of_nonneg_left h1 hd.le
  have g2 := mul_le_mul_of_nonneg_left h2 hm.le
  rw [e1] at g1
  rw [e2] at g2
  nlinarith

/-- Dropping pages that showed copying going on (because their answer is not reproduced exactly further
along) can only raise the stopping rate. -/
theorem complete_case_ge (d m m' : ℝ) (hd : 0 < d) (hm' : 0 ≤ m') (h : m' ≤ m) :
    d / (d + m) ≤ d / (d + m') := by
  apply div_le_div_of_nonneg_left hd.le (by linarith) (by linarith)

/-- Counting the pages whose ink shows neither as stops can only raise it. -/
theorem counted_as_stop_ge (d m u : ℝ) (hm : 0 ≤ m) (hu : 0 ≤ u) (hs : 0 < d + m) :
    d / (d + m) ≤ (d + u) / (d + m + u) := by
  rw [div_le_div_iff hs (by linarith)]
  nlinarith [mul_nonneg hm hu]

/-- Whatever the unknown pages would have shown (`x` of them stops), the full rate lies between counting them
all as going on and counting them all as stops. -/
theorem rate_bounds (d m u x : ℝ) (hx0 : 0 ≤ x) (hxu : x ≤ u) (hs : 0 < d + m + u) :
    d / (d + m + u) ≤ (d + x) / (d + m + u) ∧ (d + x) / (d + m + u) ≤ (d + u) / (d + m + u) := by
  constructor
  · apply div_le_div_of_nonneg_right (by linarith) hs.le
  · apply div_le_div_of_nonneg_right (by linarith) hs.le

/-- Both ends are possible: nothing in the ink excludes either. -/
theorem bounds_attained (d m u : ℝ) (hu : 0 ≤ u) :
    (∃ x, 0 ≤ x ∧ x ≤ u ∧ (d + x) / (d + m + u) = d / (d + m + u)) ∧
    (∃ x, 0 ≤ x ∧ x ≤ u ∧ (d + x) / (d + m + u) = (d + u) / (d + m + u)) :=
  ⟨⟨0, le_refl 0, hu, by simp⟩, ⟨u, hu, le_refl u, rfl⟩⟩

/-- The width of what the ink leaves open is the share of pages that show neither. -/
theorem bounds_width (d m u : ℝ) (hs : d + m + u ≠ 0) :
    (d + u) / (d + m + u) - d / (d + m + u) = u / (d + m + u) := by
  field_simp

/-- Where no page shows copying going on, "always stop" fits the ink at least as well as any other rate. -/
theorem never_shown_going_on (d q : ℝ) (hd : 0 ≤ d) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    d * Real.log q ≤ d * Real.log 1 := by
  rw [Real.log_one, mul_zero]
  exact mul_nonpos_of_nonneg_of_nonpos hd (Real.log_nonpos hq0.le hq1)

/-- And the shown rate is one, while the full rate may be as low as `d / (d + u)`. -/
theorem no_continuation_rate_one (d u : ℝ) (hd : 0 < d) (hu : 0 < u) :
    d / (d + 0) = 1 ∧ d / (d + 0 + u) < 1 := by
  constructor
  · rw [add_zero]; exact div_self hd.ne'
  · rw [div_lt_one (by linarith)]; linarith

/-! ### 4. The exactly reproduced pages hold short spans -/

/-- If a glyph of the span survives the reviser's rewording with chance at most `ρ`, the spans that are longer
than `j` survive, beyond the first `j` glyphs, at most `ρ` of the time: `p ℓ` is the mass of the spans with
`ℓ + 1` glyphs beyond `j`. -/
theorem tail_survives_le (p : ℕ → ℝ) (ρ : ℝ) (N : ℕ) (hp : ∀ ℓ, 0 ≤ p ℓ) (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) :
    ∑ ℓ in range N, p ℓ * ρ ^ (ℓ + 1) ≤ ρ * ∑ ℓ in range N, p ℓ := by
  rw [mul_sum]
  apply sum_le_sum
  intro ℓ _
  have hpow : ρ ^ ℓ ≤ 1 := by
    exact pow_le_one _ h0 h1
  have : p ℓ * ρ ^ (ℓ + 1) = ρ * p ℓ * ρ ^ ℓ := by ring
  rw [this]
  calc ρ * p ℓ * ρ ^ ℓ ≤ ρ * p ℓ * 1 :=
        mul_le_mul_of_nonneg_left hpow (mul_nonneg h0 (hp ℓ))
    _ = ρ * p ℓ := by ring

/-- Three stopping rates at one decision, in order. `P` is the mass of the spans that end there and `T` of
those that go on. The pages that show the next glyph copied hold `ρ T` of the longer spans; the exactly
reproduced pages hold `Tρ ≤ ρ T` of them. True ≤ shown ≤ exact pages only. -/
theorem true_le_shown_le_complete (P T Tρ ρ : ℝ) (hP : 0 < P) (hT : 0 ≤ T) (hρ1 : ρ ≤ 1)
    (h0 : 0 ≤ Tρ) (h : Tρ ≤ ρ * T) :
    P / (P + T) ≤ P / (P + ρ * T) ∧ P / (P + ρ * T) ≤ P / (P + Tρ) := by
  have hle : ρ * T ≤ T := by nlinarith
  exact ⟨div_le_div_of_nonneg_left hP.le (by linarith) (by linarith),
    div_le_div_of_nonneg_left hP.le (by linarith) (by linarith)⟩

/-- The shown rate overstates the truth by a factor of at most `1 / ρ`: one glyph's survival, not the whole
span's. -/
theorem shown_le_inv (P T ρ : ℝ) (hP : 0 < P) (hT : 0 ≤ T) (hρ0 : 0 < ρ) (hρ1 : ρ ≤ 1) :
    P / (P + ρ * T) ≤ (1 / ρ) * (P / (P + T)) := by
  have e : (1 / ρ) * (P / (P + T)) = P / (ρ * (P + T)) := by
    field_simp
  rw [e]
  apply div_le_div_of_nonneg_left hP.le (mul_pos hρ0 (by linarith))
  nlinarith

/-! ### 5. What an answer tells the stopping chance, through the routes that can write it -/

/-- The likelihood of an answer at a boundary: going on explains it with chance `A`, stopping with chance `B`. -/
def lik (A B q : ℝ) : ℝ := (1 - q) * A + q * B

/-- The likelihood falls with the stopping chance exactly when going on explains the answer better. -/
theorem lik_strictAnti (A B : ℝ) (h : B < A) : StrictAnti (lik A B) := by
  intro q q' hq
  unfold lik
  nlinarith

theorem lik_antitone (A B : ℝ) (h : B ≤ A) : Antitone (lik A B) := by
  intro q q' hq
  unfold lik
  nlinarith

/-- When the two routes explain the answer equally well, the answer says nothing about where the span ends;
and only then. -/
theorem no_signal_iff (A B : ℝ) : (∀ q q', lik A B q = lik A B q') ↔ A = B := by
  constructor
  · intro h
    have := h 0 1
    unfold lik at this
    linarith
  · intro h q q'
    unfold lik
    rw [h]; ring

/-- The whole range of the likelihood over the stopping chance is the difference between the routes. -/
theorem lik_range (A B : ℝ) : lik A B 0 - lik A B 1 = A - B := by
  unfold lik; ring

/-- The push on the stopping chance: the logarithm of the likelihood moves by `(B - A) / likelihood`. -/
theorem log_lik_hasDerivAt (A B q : ℝ) (hpos : lik A B q ≠ 0) :
    HasDerivAt (fun x => Real.log (lik A B x)) ((B - A) / lik A B q) q := by
  have h1 : HasDerivAt (fun x : ℝ => (1 - x) * A + x * B) (B - A) q := by
    have a := ((hasDerivAt_id q).const_sub 1).mul_const A
    have b := (hasDerivAt_id q).mul_const B
    convert a.add b using 1
    ring
  exact h1.log hpos

/-- An answer that holds the referent and that only copying can write: the likelihood is `(1 - q) A`, and no
stopping chance does better than never stopping there. -/
theorem only_copy_writes_referent (A q : ℝ) (hA : 0 ≤ A) (hq : 0 ≤ q) :
    lik A 0 q = (1 - q) * A ∧ lik A 0 q ≤ lik A 0 0 := by
  unfold lik
  constructor
  · ring
  · nlinarith

/-- A page whose answer keeps the referent (`A₁`, written by copying only) and a page whose answer drops it
(`B₂`): one stopping chance for both earns at most a quarter of what a rule that tells them apart can. -/
theorem blind_twin_likelihood (A₁ B₂ q : ℝ) (hA : 0 ≤ A₁) (hB : 0 ≤ B₂) :
    lik A₁ 0 q * lik 0 B₂ q ≤ (1 / 4) * (lik A₁ 0 0 * lik 0 B₂ 1) := by
  unfold lik
  have hq := blind_twin_quarter q
  have hAB : 0 ≤ A₁ * B₂ := mul_nonneg hA hB
  nlinarith

/-! ### 6. Borrowing from openings that were not copied -/

/-- A rate pooled over two kinds of opening lies between their two rates. -/
theorem pooled_between (d₁ n₁ d₂ n₂ : ℝ) (h1 : 0 < n₁) (h2 : 0 < n₂) (h : d₁ / n₁ ≤ d₂ / n₂) :
    d₁ / n₁ ≤ (d₁ + d₂) / (n₁ + n₂) ∧ (d₁ + d₂) / (n₁ + n₂) ≤ d₂ / n₂ := by
  rw [div_le_div_iff h1 h2] at h
  constructor
  · rw [div_le_div_iff h1 (by linarith)]; nlinarith
  · rw [div_le_div_iff (by linarith) h2]; nlinarith

/-- It is the copied openings' own rate exactly when the two kinds stop at the same rate. -/
theorem pooled_eq_of_same_rate (d₁ n₁ d₂ n₂ : ℝ) (h1 : 0 < n₁) (h2 : 0 < n₂) :
    (d₁ + d₂) / (n₁ + n₂) = d₁ / n₁ ↔ d₁ / n₁ = d₂ / n₂ := by
  have hs : 0 < n₁ + n₂ := by linarith
  rw [div_eq_div_iff hs.ne' h1.ne', div_eq_div_iff h1.ne' h2.ne']
  constructor <;> intro h <;> nlinarith

end IlmTheory.SpanEnd
