import IlmTheory.VisualRuns
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.NormNum

/-!
# Skipping improbable starts without assuming independent matches

A fixed set of admissible offsets is chosen from the optical distribution,
before drawing a possible transcription. The recurrence has to exclude
earlier **retained** hits only. An omitted hit is not evidence of survival.
-/

open Finset IlmTheory.VisualRuns
open scoped Classical
noncomputable section
namespace IlmTheory.SparseRuns

variable {Ω A : Type} [Fintype Ω]
variable {μ : Ω → ℝ} {t : Ω → ℕ → A} {p : ℕ → A → ℝ}

def retained (S : ℕ → Prop) (t : Ω → ℕ → A) (w : ℕ → A) (k i : ℕ) (ω : Ω) : Prop :=
  S i ∧ occurs t w k i ω

def earliest (S : ℕ → Prop) (t : Ω → ℕ → A) (w : ℕ → A) (k j : ℕ) (ω : Ω) : Prop :=
  (∀ i, i < j → ¬retained S t w k i ω) ∧ retained S t w k j ω

omit [Fintype Ω] in
theorem determined (S : ℕ → Prop) (w : ℕ → A) (k i n : ℕ) (hi : i+k ≤ n) :
    uses t (earliest S t w k i) n := by
  intro a b hab
  have h (j : ℕ) (hj : j ≤ i) : retained S t w k j a ↔ retained S t w k j b := by
    refine and_congr Iff.rfl ?_
    unfold occurs
    exact forall_congr' (fun u => forall_congr' (fun hu => by rw [hab (j+u) (by omega)]))
  exact and_congr (forall_congr' fun j => forall_congr' fun hj => not_congr (h j (by omega)))
    (h i (le_refl _))

theorem survive (μ : Ω → ℝ) (S : ℕ → Prop) (t : Ω → ℕ → A) (w : ℕ → A)
    (k n : ℕ) (e : Ω → Prop) :
    mass μ (fun ω => (∀ i, i < n → ¬retained S t w k i ω) ∧ e ω) =
    mass μ e - ∑ i ∈ range n, mass μ (fun ω => earliest S t w k i ω ∧ e ω) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ← sub_sub, ← ih]
    unfold mass
    rw [← sum_sub_distrib]
    apply sum_congr rfl
    intro a _
    have step : (∀ i, i < n+1 → ¬retained S t w k i a) ↔
        (∀ i, i < n → ¬retained S t w k i a) ∧ ¬retained S t w k n a := by
      constructor
      · exact fun h => ⟨fun i hi => h i (by omega),h n (by omega)⟩
      · rintro ⟨h₁,h₂⟩ i hi
        by_cases h : i = n
        · exact h.symm ▸ h₂
        exact h₁ i (by omega)
    simp only [step,earliest]
    by_cases a₀ : e a <;> by_cases a₁ : retained S t w k n a <;> simp [a₀,a₁]

theorem no_start (S : ℕ → Prop) (t : Ω → ℕ → A) (w : ℕ → A) (k i : ℕ)
    (hs : ¬S i) : mass μ (earliest S t w k i) = 0 := by
  simp [mass,earliest,retained,hs]

theorem retained_overlap (S : ℕ → Prop) (H : ProductLaw μ t p) (w : ℕ → A)
    {k i j : ℕ} (lt : i < j) (over : j < i+k) :
    mass μ (fun ω => earliest S t w k i ω ∧ occurs t w k j ω) =
      if border w k (j-i) then
        mass μ (earliest S t w k i) * window p (fun r => w (k-(j-i)+r)) (j-i) (i+k)
      else 0 := by
  by_cases h : border w k (j-i)
  · rw [if_pos h, ← window_prefix H _ _ _ _ (determined S w k i _ (le_refl _))]
    apply mass_ext
    intro a
    constructor
    · exact fun ⟨hi,hj⟩ => ⟨hi, ((shared_window w lt over a hi.2.2).mp hj).2⟩
    exact fun ⟨hi,hj⟩ => ⟨hi,(shared_window w lt over a hi.2.2).mpr ⟨h,hj⟩⟩
  · rw [if_neg h]
    unfold mass
    apply sum_eq_zero
    intro a _
    exact if_neg (fun ⟨hi,hj⟩ => h ((shared_window w lt over a hi.2.2).mp hj).1)

/-- Prefix survival times window probability, less at most k-1 compatible
self-overlaps. A single product of marginal complements would be wrong. -/
theorem recurrence (S : ℕ → Prop) (H : ProductLaw μ t p) (norm : ∑ ω, μ ω = 1)
    (w : ℕ → A) (k j : ℕ) (hk : 0 < k) (hs : S j) :
    mass μ (earliest S t w k j) =
      (1 - ∑ i ∈ range (j+1-k), mass μ (earliest S t w k i)) * window p w k j -
       ∑ i ∈ (range j).filter (fun i => j < i+k),
        if border w k (j-i) then
          mass μ (earliest S t w k i) * window p (fun r => w (k-(j-i)+r)) (j-i) (i+k)
        else 0 := by
  let a : ℕ → ℝ := fun i => mass μ (fun ω => earliest S t w k i ω ∧ occurs t w k j ω)
  have eq : mass μ (earliest S t w k j) = mass μ (occurs t w k j) - ∑ i ∈ range j, a i := by
    have e : earliest S t w k j =
        fun ω => (∀ i, i < j → ¬retained S t w k i ω) ∧ occurs t w k j ω := by
      ext ω
      exact and_congr Iff.rfl ⟨fun h => h.2,fun h => ⟨hs,h⟩⟩
    rw [e]
    exact survive μ S t w k j (occurs t w k j)
  have left : (range j).filter (fun i => ¬j < i+k) = range (j+1-k) := by
    ext i
    simp only [mem_filter,mem_range]
    omega
  have separate : (∑ i ∈ range (j+1-k), a i) =
      (∑ i ∈ range (j+1-k), mass μ (earliest S t w k i)) * window p w k j := by
    rw [sum_mul]
    apply sum_congr rfl
    intro i hi
    rw [mem_range] at hi
    exact window_prefix H _ _ _ _ (determined S w k i j (by omega))
  have shared := sum_congr (s₁ := (range j).filter (fun i => j < i+k)) rfl
    (fun i hi => retained_overlap S H w (mem_range.mp (mem_filter.mp hi).1) (mem_filter.mp hi).2)
  rw [eq, window_mass H norm, ← sum_filter_add_sum_filter_not (range j) (fun i => j < i+k) a,
      left, separate]
  dsimp only [a]
  rw [shared]
  ring

theorem retained_hits (S : ℕ → Prop) (μ : Ω → ℝ) (t : Ω → ℕ → A) (w : ℕ → A) (k n : ℕ) :
    mass μ (fun ω => ∃ i, i < n ∧ retained S t w k i ω) =
      ∑ i ∈ range n, mass μ (earliest S t w k i) := by
  have h := survive μ S t w k n (fun _ => True)
  simp only [and_true] at h
  rw [← sub_sub_cancel (mass μ fun _ => True) (∑ i ∈ range n, mass μ (earliest S t w k i)), ← h]
  unfold mass
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro a _
  by_cases e : ∃ i, i < n ∧ retained S t w k i a
  · obtain ⟨j,hj,hj'⟩ := e
    have hn : ¬(∀ i, i < n → ¬retained S t w k i a) := fun u => u j hj hj'
    rw [if_pos (show ∃ i, i<n ∧ retained S t w k i a from ⟨j,hj,hj'⟩),if_pos trivial, if_neg hn, sub_zero]
  rw [if_neg e, if_pos trivial]
  push_neg at e
  rw [if_pos e, sub_self]

/-- A distribution-free error estimate. Earlier retained starts may overlap arbitrarily.
The right side charges a discarded start even if another hit already explained it. -/
theorem discarded_sum (S : ℕ → Prop) (nonneg : ∀ x, 0 ≤ μ x)
    (t : Ω → ℕ → A) (w : ℕ → A) (k n : ℕ) :
    let gap := mass μ (fun ω => ∃ i, i<n ∧ occurs t w k i ω) -
                ∑ i ∈ range n, mass μ (earliest S t w k i)
    0 ≤ gap ∧ gap ≤ ∑ i ∈ range n, if S i then 0 else mass μ (occurs t w k i) := by
  dsimp only
  rw [← retained_hits]
  let value (i : ℕ) (x : Ω) : ℝ := if S i then 0 else if occurs t w k i x then μ x else 0
  have value_nonneg (i : ℕ) (x : Ω) : 0 ≤ value i x := by
    dsimp only [value]
    split_ifs <;> first | exact le_refl _ | exact nonneg x
  have rewrite (i : ℕ) : (if S i then 0 else mass μ (occurs t w k i)) =
      ∑ x, value i x := by by_cases h : S i <;> simp [value,h,mass]
  simp_rw [rewrite]
  rw [sum_comm]
  unfold mass
  rw [← sum_sub_distrib]
  constructor
  · refine sum_nonneg ?_
    intro x _
    by_cases h : ∃ i, i < n ∧ retained S t w k i x
    · obtain ⟨i,hi,s,wit⟩ := h
      have both : ∃ j, j < n ∧ retained S t w k j x := ⟨i,hi,s,wit⟩
      rw [if_pos both,if_pos (show ∃ j, j < n ∧ occurs t w k j x from ⟨i,hi,wit⟩),sub_self]
    rw [if_neg h,sub_zero]
    split <;> first | exact le_refl _ | exact nonneg x
  · refine sum_le_sum ?_
    intro x _
    have base : 0 ≤ ∑ i ∈ range n, value i x :=
      sum_nonneg (fun i _ => value_nonneg i x)
    by_cases h : ∃ i, i < n ∧ retained S t w k i x
    · rw [if_pos h]
      obtain ⟨i,hi,_,wit⟩ := h
      rw [if_pos (show ∃ j, j < n ∧ occurs t w k j x from ⟨i,hi,wit⟩),sub_self]
      exact base
    rw [if_neg h,sub_zero]
    split
    · rename_i hit
      obtain ⟨i,hi,wit⟩ := hit
      have omitted : ¬ S i := fun s => h ⟨i,hi,s,wit⟩
      have eq : value i x = μ x := by simp [value,omitted,wit]
      apply le_trans eq.ge
      exact single_le_sum (f := fun i => value i x) (fun j _ => value_nonneg j x) (mem_range.mpr hi)
    exact base

theorem reader_bound (S : ℕ → Prop) (nonneg : ∀ x, 0 ≤ μ x)
    (H : ProductLaw μ t p) (norm : ∑ x, μ x = 1)
    (w : ℕ → A) (k n : ℕ) (hn : n ≤ 960)
    (skip : ∀ i, i < n → ¬S i → window p w k i ≤ 1 / (2:ℝ)^36) :
    let gap := mass μ (fun ω => ∃ i, i<n ∧ occurs t w k i ω) -
                ∑ i ∈ range n, mass μ (earliest S t w k i)
    0 ≤ gap ∧ gap < 1 / (2:ℝ)^26 := by
  have e := discarded_sum S nonneg t w k n
  refine ⟨e.1, lt_of_le_of_lt e.2 ?_⟩
  calc
    _ ≤ ∑ _ ∈ range n, (1 / (2:ℝ)^36) := by
      apply sum_le_sum
      intro i hi
      split
      · norm_num
      · rename_i omit_i
        rw [window_mass H norm]
        exact skip i (mem_range.mp hi) omit_i
    _ = (n:ℝ) * (1 / (2:ℝ)^36) := by simp [nsmul_eq_mul]
    _ ≤ (960:ℝ) * (1 / (2:ℝ)^36) :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hn) (by norm_num)
    _ < 1 / (2:ℝ)^26 := by norm_num

end IlmTheory.SparseRuns
