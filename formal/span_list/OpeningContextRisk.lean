import Mathlib

namespace OpeningContextRisk

/-- With fixed extracted evidence, a grammatical opening is a decision.
The weights need not sum to one: measured counts and probabilities both work. -/
theorem grouped_advantage {C A : Type*} (contexts : Finset C)
    (mass : C → A → ℝ) (best : C → A) (pooled : A)
    (hbest : ∀ c ∈ contexts, ∀ a, mass c a ≤ mass c (best c)) :
    0 ≤ ∑ c ∈ contexts, (mass c (best c) - mass c pooled) := by
  apply Finset.sum_nonneg
  intro c hc
  exact sub_nonneg.mpr (hbest c hc pooled)

/-- Context makes a strict difference exactly when a positive-mass advantage
over the pooled decision occurs in at least one context. Merely having more
input features is insufficient. -/
theorem improvement_iff {C A : Type*} (contexts : Finset C)
    (mass : C → A → ℝ) (best : C → A) (pooled : A)
    (hbest : ∀ c ∈ contexts, ∀ a, mass c a ≤ mass c (best c)) :
    (∑ c ∈ contexts, mass c pooled) < (∑ c ∈ contexts, mass c (best c)) ↔
      ∃ c ∈ contexts, mass c pooled < mass c (best c) := by
  classical
  constructor
  · intro h
    by_contra! hn
    exact (not_lt_of_ge (Finset.sum_le_sum hn)) h
  · rintro ⟨c, hc, hlt⟩
    exact Finset.sum_lt_sum (fun i hi => hbest i hi pooled) ⟨c,hc,hlt⟩

/-- Even a perfect emitter of the evidence tail has to choose between
two different grounded readings if its observable clause opening is identical.
The smaller case weight is then a lower bound on error mass. -/
theorem ambiguous_binding {O A : Type*} [DecidableEq A] (read : O → A)
    (u v : O) (a b : A) (p q : ℝ) (_hp : 0 ≤ p) (hq : 0 ≤ q)
    (same : u = v) (distinct : a ≠ b) :
    min p q ≤ (if read u = a then 0 else p) + (if read v = b then 0 else q) := by
  subst v
  by_cases h : read u = a
  · have k : read u ≠ b := h ▸ distinct
    simpa only [if_pos h, if_neg k, zero_add] using min_le_right p q
  · by_cases k : read u = b
    · simpa only [if_neg h, if_pos k, add_zero] using min_le_left p q
    · simpa only [if_neg h, if_neg k] using (le_trans (min_le_left p q) (le_add_of_nonneg_right hq))

#print axioms grouped_advantage
#print axioms improvement_iff
#print axioms ambiguous_binding

end OpeningContextRisk
