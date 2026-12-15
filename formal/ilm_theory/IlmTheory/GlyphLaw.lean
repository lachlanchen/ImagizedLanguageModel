import IlmTheory.Information
import Mathlib.Data.Fintype.Sigma
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# A categorical law on a disjoint union of picture banks

A direct drawing is a group of one. A smaller last group has its actual size.
The scoring rule applies to distinct physical outcomes, before any reading.
The root logit adds log group size. The local law may use shared parameters.
All identities are in real arithmetic. Ties, rounded scores and hardware
costs are separate empirical questions.
-/

namespace IlmTheory.GlyphLaw

open Finset Real

variable {J : Type*} [Fintype J]

noncomputable def soft (s : J → ℝ) (j : J) : ℝ :=
  exp (s j) / ∑ k, exp (s k)

theorem soft_pos [Nonempty J] (s : J → ℝ) (j : J) : 0 < soft s j :=
  div_pos (exp_pos _) (sum_pos (fun _ _ => exp_pos _) univ_nonempty)

theorem soft_sum [Nonempty J] (s : J → ℝ) : ∑ j, soft s j = 1 := by
  unfold soft
  rw [← sum_div]
  exact div_self (sum_pos (fun _ _ => exp_pos _) univ_nonempty).ne'

theorem soft_shift (s : J → ℝ) (c : ℝ) (j : J) :
    soft (fun i => s i + c) j = soft s j := by
  unfold soft
  simp only [exp_add, ← sum_mul]
  exact mul_div_mul_right _ _ (exp_pos c).ne'

/-- A row can be centred in the zero-sum logit space without changing its law. -/
theorem soft_center (s : J → ℝ) (j : J) :
    soft (fun i => s i - (∑ k, s k) / Fintype.card J) j = soft s j := by
  simp only [sub_eq_add_neg]
  exact soft_shift s _ j

/-- Log odds recover a difference of row scores, even when the row normalizer is shared. -/
theorem log_odds [Nonempty J] (s : J → ℝ) (i j : J) :
    log (soft s i) - log (soft s j) = s i - s j := by
  have hp : 0 < ∑ k, exp (s k) := sum_pos (fun _ _ => exp_pos _) univ_nonempty
  simp only [soft, log_div (exp_pos _).ne' hp.ne', log_exp]
  ring

variable {G : Type*} {V : G → Type*} [Fintype G] [∀ g, Fintype (V g)]
variable (b : G → ℝ) (u : ∀ g, V g → ℝ)

noncomputable def sizeAdjusted (V : G → Type*) [∀ g, Fintype (V g)] (b : G → ℝ) (g : G) : ℝ :=
  b g + log (Fintype.card (V g))

noncomputable def grouped (i : Sigma V) : ℝ :=
  soft (sizeAdjusted V b) i.1 * soft (u i.1) i.2

noncomputable def flat (i : Sigma V) : ℝ :=
  b i.1 + u i.1 i.2 - log ((∑ j, exp (u i.1 j)) / Fintype.card (V i.1))

variable [∀ g, Nonempty (V g)]

omit [Fintype G] in
/-- The scores within a group integrate exactly to that group's prior weight. -/
theorem flat_exp (g : G) (j : V g) :
    exp (flat b u ⟨g,j⟩) = exp (sizeAdjusted V b g) * soft (u g) j := by
  have hz : 0 < ∑ k, exp (u g k) := sum_pos (fun _ _ => exp_pos _) univ_nonempty
  have hn : (0 : ℝ) < Fintype.card (V g) := Nat.cast_pos.mpr Fintype.card_pos
  simp only [flat, soft, sizeAdjusted, exp_sub, exp_add, exp_log (div_pos hz hn), exp_log hn]
  rw [div_div_eq_mul_div]
  ring

theorem partition :
    ∑ i, exp (flat b u i) = ∑ g, exp (sizeAdjusted V b g) := by
  classical
  change ∑ i ∈ univ.sigma (fun g => (univ : Finset (V g))), exp (flat b u i) = _
  rw [Finset.sum_sigma]
  apply sum_congr rfl
  intro g _
  simp only [flat_exp, ← mul_sum, soft_sum, mul_one]

theorem flatten (i : Sigma V) : soft (flat b u) i = grouped b u i := by
  obtain ⟨g,j⟩ := i
  unfold grouped
  simp only [soft, partition b u, flat_exp]
  ring

omit [Fintype G] in
/-- Any per-group constant local row cancels. Equal bare root logits thus
give exactly equal masses for every picture, including the final short row. -/
theorem equal_scores (a : ℝ) (levels : G → ℝ) (i : Sigma V) :
    flat (fun _ => a) (fun g (_ : V g) => levels g) i = a := by
  have hn : (Fintype.card (V i.1) : ℝ) ≠ 0 := (Nat.cast_pos.mpr Fintype.card_pos).ne'
  simp only [flat, sum_const, card_univ, nsmul_eq_mul, mul_div_cancel_left₀ _ hn, log_exp]
  ring

omit [Fintype G] [∀ g, Nonempty (V g)] in
/-- Without tying, a partition alone loses no strictly positive law. The
root learns the log of each group's *mean* probability per picture. -/
theorem flat_inverse (p : Sigma V → ℝ) (hp : ∀ i, 0 < p i) (i : Sigma V) :
    flat (fun g => log ((∑ j, p ⟨g,j⟩) / Fintype.card (V g)))
      (fun g j => log (p ⟨g,j⟩)) i = log (p i) := by
  obtain ⟨g,j⟩ := i
  simp only [flat, exp_log (hp _)]
  ring

theorem grouped_inverse (p : Sigma V → ℝ) (hp : ∀ i, 0 < p i)
    (ht : ∑ i, p i = 1) (i : Sigma V) :
    grouped (fun g => log ((∑ j, p ⟨g,j⟩) / Fintype.card (V g)))
      (fun g j => log (p ⟨g,j⟩)) i = p i := by
  rw [← flatten]
  simp only [soft, flat_inverse p hp, exp_log (hp _), ht, div_one]

theorem neutral_law (a : ℝ) (levels : G → ℝ) (i : Sigma V) :
    grouped (fun _ => a) (fun g (_ : V g) => levels g) i =
      1 / (Fintype.card (Sigma V) : ℝ) := by
  rw [← flatten]
  simp only [soft, equal_scores, sum_const, card_univ, nsmul_eq_mul]
  have h := mul_div_mul_right (1 : ℝ) (Fintype.card (Sigma V) : ℝ) (exp_pos a).ne'
  simpa only [one_mul] using h

variable [Nonempty G]

theorem grouped_sum : ∑ i, grouped b u i = 1 := by
  obtain ⟨g⟩ := (inferInstance : Nonempty G)
  obtain ⟨j⟩ := (inferInstance : Nonempty (V g))
  letI : Nonempty (Sigma V) := ⟨⟨g, j⟩⟩
  simp_rw [← flatten b u]
  exact soft_sum _

theorem grouped_pos (i : Sigma V) : 0 < grouped b u i :=
  mul_pos (soft_pos _ _) (soft_pos _ _)

theorem grouped_le_root (i : Sigma V) :
    grouped b u i ≤ soft (sizeAdjusted V b) i.1 := by
  have hu : soft (u i.1) i.2 ≤ 1 := calc
    _ ≤ ∑ j, soft (u i.1) j := single_le_sum (f := soft (u i.1))
      (fun _ _ => (soft_pos _ _).le) (mem_univ _)
    _ = _ := soft_sum _
  exact mul_le_of_le_one_right (soft_pos _ _).le hu

/-- A lower bound attained by a single picture suffices. We may retain more
groups, but must not drop a group at equality if every tie is needed. -/
theorem all_modes_retained (incumbent winner : Sigma V)
    (h : ∀ i, grouped b u i ≤ grouped b u winner) :
    grouped b u incumbent ≤ soft (sizeAdjusted V b) winner.1 :=
  le_trans (h incumbent) (grouped_le_root b u winner)

/-- If a winner of the retained search is no worse than the incumbent, it
is a global winner as well. This includes every tied maximum. -/
theorem retained_is_global (incumbent winner : Sigma V)
    (h : ∀ i : Sigma V, grouped b u incumbent ≤ soft (sizeAdjusted V b) i.1 →
                         grouped b u i ≤ grouped b u winner) :
    ∀ i, grouped b u i ≤ grouped b u winner := by
  intro i
  by_cases hkeep : grouped b u incumbent ≤ soft (sizeAdjusted V b) i.1
  · exact h i hkeep
  · have hw := h incumbent (grouped_le_root b u incumbent)
    exact le_trans (grouped_le_root b u i) (le_trans (le_of_not_ge hkeep) hw)

/-- Observations of two members of a group isolate the conditional law:
different root calibration cannot change the within-group odds. -/
theorem within_odds (g : G) (i j : V g) :
    log (grouped b u ⟨g,i⟩) - log (grouped b u ⟨g,j⟩) = u g i - u g j := by
  simp only [grouped, log_mul (soft_pos _ _).ne' (soft_pos _ _).ne']
  rw [add_sub_add_left_eq_sub]
  exact log_odds _ _ _

/-- Any linear constraint on differences of shared rows is inherited by the
log odds of every group that uses those rows. This holds whatever nonlinear
network supplies the features. -/
theorem shared_constraint {K : Type*} [Fintype K]
    (w : J → K → ℝ) (z : K → ℝ) (base : J) (c : J → ℝ)
    (null : ∀ k, ∑ j, c j * (w j k - w base k) = 0) :
    let s := fun j => ∑ k, w j k * z k
    ∑ j, c j * (log (soft s j) - log (soft s base)) = 0 := by
  letI : Nonempty J := ⟨base⟩
  dsimp only
  simp_rw [log_odds, ← sum_sub_distrib, ← sub_mul, mul_sum, ← mul_assoc]
  rw [sum_comm]
  simp_rw [← sum_mul, null, zero_mul, sum_const_zero]

/-- Conditional negative log likelihood adds to the root loss exactly. -/
theorem split_cost (i : Sigma V) :
    -log (grouped b u i) = -log (soft (sizeAdjusted V b) i.1) - log (soft (u i.1) i.2) := by
  unfold grouped
  rw [log_mul (soft_pos _ _).ne' (soft_pos _ _).ne']
  ring

end IlmTheory.GlyphLaw
