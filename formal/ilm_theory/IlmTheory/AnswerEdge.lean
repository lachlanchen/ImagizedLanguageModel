import IlmTheory.Information
import Mathlib.Tactic.Ring

/-!
# What changes when a target strip is indexed from its other end?

Fix the state before drawing. N indexes possible lengths, J slots, A
visible marks including a vacancy. No independence of the target slots
is needed. Only the *loss* is additive. The permutation may depend on
length but must be fixed inside each length. In particular, it may
reflect the active prefix of a row while fixing its vacant suffix.
-/

open Finset Real

namespace IlmTheory.AnswerEdge
noncomputable section

variable {A J N : Type*} [Fintype A] [Fintype J] [Fintype N]

def mix (w : N → ℝ) (p : N → A → ℝ) (a : A) : ℝ := ∑ n, w n * p n a

def info (w : N → ℝ) (p : N → A → ℝ) : ℝ :=
  ∑ n, w n * kl (p n) (mix w p)

theorem mass (w : N → ℝ) (p : N → A → ℝ)
    (hw : ∑ n, w n = 1) (hp : ∀ n, ∑ a, p n a = 1) :
    ∑ a, mix w p a = 1 := by
  unfold mix
  rw [sum_comm]
  simp_rw [← mul_sum, hp, mul_one]
  exact hw

omit [Fintype A] in
theorem dominates (w : N → ℝ) (p : N → A → ℝ)
    (hw : ∀ n, 0 ≤ w n) (hp : ∀ n a, 0 ≤ p n a) (n : N) (a : A) :
    w n * p n a ≤ mix w p a :=
  single_le_sum (f := fun m => w m * p m a)
    (fun m _ => mul_nonneg (hw m) (hp m a)) (mem_univ n)

theorem mixture_entropy (w : N → ℝ) (p : N → A → ℝ)
    (hw : ∀ n, 0 ≤ w n) (hp : ∀ n a, 0 ≤ p n a) :
    entropy (mix w p) = (∑ n, w n * entropy (p n)) + info w p := by
  have linear : entropy (mix w p) = ∑ n, w n * crossEntropy (p n) (mix w p) := by
    unfold entropy crossEntropy
    simp only [mix, sum_mul, mul_sum, mul_assoc]
    rw [sum_comm]
  rw [linear]
  unfold info
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro n _
  rcases (hw n).eq_or_lt with z | t
  · rw [← z]
    simp
  · have same : ∀ a, 0 < p n a → 0 < mix w p a :=
      fun a h => lt_of_lt_of_le (mul_pos t h) (dominates w p hw hp n a)
    rw [crossEntropy_eq _ _ same (hp n), mul_add]

theorem info_nonneg (w : N → ℝ) (p : N → A → ℝ)
    (hw : ∀ n, 0 ≤ w n) (hp : ∀ n a, 0 ≤ p n a)
    (hw1 : ∑ n, w n = 1) (hp1 : ∀ n, ∑ a, p n a = 1) :
    0 ≤ info w p := by
  have hm : ∀ a, 0 ≤ mix w p a :=
    fun a => sum_nonneg (fun n _ => mul_nonneg (hw n) (hp n a))
  apply sum_nonneg
  intro n _
  rcases (hw n).eq_or_lt with z | t
  · rw [← z, zero_mul]
  · have same : ∀ a, 0 < p n a → 0 < mix w p a :=
      fun a h => lt_of_lt_of_le (mul_pos t h) (dominates w p hw hp n a)
    exact mul_nonneg t.le (gibbs _ _ (hp n) hm same (hp1 n) (mass w p hw1 hp1).le)

/-- No one slot can expose more length information than the length contains. -/
theorem info_le_length (w : N → ℝ) (p : N → A → ℝ)
    (hw : ∀ n, 0 ≤ w n) (hp : ∀ n a, 0 ≤ p n a)
    (hp1 : ∀ n, ∑ a, p n a = 1) :
    info w p ≤ entropy w := by
  unfold info entropy crossEntropy
  apply sum_le_sum
  intro n _
  rcases (hw n).eq_or_lt with z | t
  · rw [← z, zero_mul, zero_mul]
  · apply mul_le_mul_of_nonneg_left _ t.le
    calc
      kl (p n) (mix w p) ≤ ∑ a, p n a * (-log (w n)) := by
        unfold kl
        apply sum_le_sum
        intro a _
        rcases (hp n a).eq_or_lt with z | h
        · rw [← z, zero_mul, zero_mul]
        · apply mul_le_mul_of_nonneg_left _ h.le
          have bound := dominates w p hw hp n a
          have good := lt_of_lt_of_le (mul_pos t h) bound
          rw [← log_inv]
          apply log_le_log (div_pos h good)
          rw [div_le_iff₀ good, ← one_div, div_mul_eq_mul_div, one_mul,
            le_div_iff₀ t, mul_comm]
          exact bound
      _ = -log (w n) := by rw [← sum_mul, hp1, one_mul]

def anyRisk (p q : J → A → ℝ) : ℝ := ∑ j, crossEntropy (p j) (q j)

def best (p : J → A → ℝ) : ℝ := ∑ j, entropy (p j)

/-- The lower bound is attained by predicting each true marginal. -/
theorem parallel_optimum (p q : J → A → ℝ)
    (hp : ∀ j a, 0 ≤ p j a) (hq : ∀ j a, 0 ≤ q j a)
    (hs : ∀ j a, 0 < p j a → 0 < q j a)
    (hp1 : ∀ j, ∑ a, p j a = 1) (hq1 : ∀ j, ∑ a, q j a ≤ 1) :
    anyRisk p p = best p ∧ best p ≤ anyRisk p q :=
  ⟨rfl, sum_le_sum (fun j _ => crossEntropy_ge_entropy _ _ (hp j) (hq j)
    (hs j) (hp1 j) (hq1 j))⟩

theorem fixed_length (p q : J → A → ℝ) (σ : Equiv.Perm J) :
    anyRisk (fun j => p (σ j)) (fun j => q (σ j)) = anyRisk p q :=
  Equiv.sum_comp σ (fun j => crossEntropy (p j) (q j))

def marginals (w : N → ℝ) (p : N → J → A → ℝ) (j : J) : A → ℝ :=
  mix w (fun n => p n j)

def dependence (w : N → ℝ) (p : N → J → A → ℝ) : ℝ :=
  ∑ j, info w (fun n => p n j)

theorem parallel_decomposition (w : N → ℝ) (p : N → J → A → ℝ)
    (hw : ∀ n, 0 ≤ w n) (hp : ∀ n j a, 0 ≤ p n j a) :
    best (marginals w p) = (∑ n, w n * best (p n)) + dependence w p := by
  unfold best marginals dependence
  simp_rw [fun j => mixture_entropy w (fun n => p n j) hw (fun n => hp n j)]
  rw [sum_add_distrib]
  congr 1
  rw [sum_comm]
  simp only [mul_sum]

theorem edge_gap (w : N → ℝ) (p q : N → J → A → ℝ)
    (hw : ∀ n, 0 ≤ w n) (hp : ∀ n j a, 0 ≤ p n j a)
    (σ : N → Equiv.Perm J) (h : ∀ n j, q n j = p n (σ n j)) :
    best (marginals w p) - best (marginals w q) =
      dependence w p - dependence w q := by
  have hq : ∀ n j a, 0 ≤ q n j a := by
    intro n j a
    rw [h]
    exact hp n (σ n j) a
  have same : ∀ n, best (q n) = best (p n) := by
    intro n
    unfold best
    simp_rw [h]
    exact Equiv.sum_comp (σ n) (fun j => entropy (p n j))
  rw [parallel_decomposition w p hw hp, parallel_decomposition w q hw hq]
  simp_rw [same]
  ring

/-- A common state-dependent head can still have positive approximation error. -/
theorem fit_gap (p q a b : J → A → ℝ) :
    anyRisk p a - anyRisk q b =
      best p - best q + ((anyRisk p a - best p) - (anyRisk q b - best q)) := by
  ring

/-!
Tighter bound. Both directions expose identical empty cells. Let b j
be the probability that j is filled. Let w j be the length law conditional
on j being filled. For an always vacant slot any probability law will do.
-/
def pad (b : ℝ) (p : A → ℝ) : Option A → ℝ
  | none => 1 - b
  | some a => b * p a

def binary (b : ℝ) : ℝ := (1-b) * (-log (1-b)) + b * (-log b)

theorem separate_vacancy (b : ℝ) (p : A → ℝ) (hp : ∑ a, p a = 1) :
    entropy (pad b p) = binary b + b * entropy p := by
  have term : ∀ a, b * p a * -log (b * p a) =
      p a * (b * -log b) + b * (p a * -log (p a)) := by
    intro a
    by_cases h : b = 0
    · simp [h]
    by_cases u : p a = 0
    · simp [u]
    rw [log_mul h u]
    ring
  unfold entropy crossEntropy binary
  rw [Fintype.sum_option]
  simp only [pad, term, sum_add_distrib, ← sum_mul, hp, one_mul, ← mul_sum]
  ring

def active (b : J → ℝ) (w : J → N → ℝ) (p : J → N → A → ℝ) : ℝ :=
  ∑ j, b j * info (w j) (p j)

def budget (b : J → ℝ) (w : J → N → ℝ) : ℝ :=
  ∑ j, b j * entropy (w j)

def padded (b : J → ℝ) (w : J → N → ℝ) (p : J → N → A → ℝ) (j : J) : Option A → ℝ :=
  pad (b j) (mix (w j) (p j))

theorem active_bounds (b : J → ℝ) (w : J → N → ℝ) (p : J → N → A → ℝ)
    (hb : ∀ j, 0 ≤ b j) (hw : ∀ j n, 0 ≤ w j n)
    (hp : ∀ j n a, 0 ≤ p j n a) (hw1 : ∀ j, ∑ n, w j n = 1)
    (hp1 : ∀ j n, ∑ a, p j n a = 1) :
    0 ≤ active b w p ∧ active b w p ≤ budget b w := by
  constructor
  · exact sum_nonneg (fun j _ => mul_nonneg (hb j)
      (info_nonneg _ _ (hw j) (hp j) (hw1 j) (hp1 j)))
  · exact sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left
      (info_le_length _ _ (hw j) (hp j) (hp1 j)) (hb j))

theorem padded_decomposition (b : J → ℝ) (w : J → N → ℝ) (p : J → N → A → ℝ)
    (hw : ∀ j n, 0 ≤ w j n) (hp : ∀ j n a, 0 ≤ p j n a)
    (hw1 : ∀ j, ∑ n, w j n = 1) (hp1 : ∀ j n, ∑ a, p j n a = 1) :
    best (padded b w p) = (∑ j, binary (b j)) +
      (∑ n, ∑ j, (b j * w j n) * entropy (p j n)) + active b w p := by
  rw [sum_comm (f := fun n j => (b j * w j n) * entropy (p j n))]
  unfold best padded active
  rw [← sum_add_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  rw [separate_vacancy _ _ (mass _ _ (hw1 j) (hp1 j)),
      mixture_entropy _ _ (hw j) (hp j), mul_add, mul_sum, ← add_assoc]
  simp only [mul_assoc]

/-- Reindexing the occupied slots preserves within-length entropy. Neither
alignment can win by more than the active length uncertainty in total. -/
theorem length_budget (b : J → ℝ) (w : J → N → ℝ) (p q : J → N → A → ℝ)
    (hb : ∀ j, 0 ≤ b j) (hw : ∀ j n, 0 ≤ w j n)
    (hp : ∀ j n a, 0 ≤ p j n a) (hw1 : ∀ j, ∑ n, w j n = 1)
    (hp1 : ∀ j n, ∑ a, p j n a = 1) (σ : N → Equiv.Perm J)
    (hm : ∀ n j, b j * w j n = b (σ n j) * w (σ n j) n)
    (hq : ∀ n j, q j n = p (σ n j) n) :
    |best (padded b w p) - best (padded b w q)| ≤ budget b w := by
  have h : ∀ j n a, 0 ≤ q j n a := by
    intro j n
    rw [hq]
    exact hp _ _
  have one : ∀ j n, ∑ a, q j n a = 1 := by
    intro j n
    simp only [hq, hp1]
  have same : ∀ n, (∑ j, b j * w j n * entropy (q j n)) =
      ∑ j, b j * w j n * entropy (p j n) := by
    intro n
    refine Eq.trans ?_ (Equiv.sum_comp (σ n) (fun j => b j * w j n * entropy (p j n)))
    apply sum_congr rfl
    intro j _
    rw [hq, hm n j]
  rw [padded_decomposition _ _ _ hw hp hw1 hp1, padded_decomposition _ _ _ hw h hw1 one]
  simp_rw [same]
  rw [add_sub_add_left_eq_sub]
  have a := active_bounds _ _ _ hb hw hp hw1 hp1
  have c := active_bounds _ _ _ hb hw h hw1 one
  exact abs_le.mpr ⟨by linarith [a.1,c.2], by linarith [a.2,c.1]⟩

end
end IlmTheory.AnswerEdge
