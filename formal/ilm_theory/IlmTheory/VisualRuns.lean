import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Ring

/-!
# Marginal features for uncertain pictures

A finite ensemble of strings carries a product law over positions.
The page length can be arbitrary. Beyond it, extend with a deterministic
constant. Only one-step independence of the past is required below.
The input letter type need not have a character encoding.
-/

open Finset
open scoped Classical
noncomputable section
namespace IlmTheory.VisualRuns

variable {Ω A : Type} [Fintype Ω]

def mass (μ : Ω → ℝ) (event : Ω → Prop) : ℝ :=
  ∑ ω, if event ω then μ ω else 0

def uses (t : Ω → ℕ → A) (event : Ω → Prop) (n : ℕ) : Prop :=
  ∀ a b, (∀ i, i < n → t a i = t b i) → (event a ↔ event b)

def ProductLaw (μ : Ω → ℝ) (t : Ω → ℕ → A) (p : ℕ → A → ℝ) : Prop :=
  ∀ (e : Ω → Prop) (n : ℕ) (v : A), uses t e n →
    mass μ (fun ω => e ω ∧ t ω n = v) = mass μ e * p n v

def occurs (t : Ω → ℕ → A) (w : ℕ → A) (k j : ℕ) (ω : Ω) : Prop :=
  ∀ i, i < k → t ω (j+i) = w i

def first (t : Ω → ℕ → A) (w : ℕ → A) (k j : ℕ) (ω : Ω) : Prop :=
  (∀ i, i < j → ¬occurs t w k i ω) ∧ occurs t w k j ω

def window (p : ℕ → A → ℝ) (w : ℕ → A) (k j : ℕ) : ℝ :=
  ∏ i ∈ range k, p (j+i) (w i)

def border (w : ℕ → A) (k d : ℕ) : Prop :=
  ∀ i, i+d < k → w (i+d) = w i

variable {μ : Ω → ℝ} {t : Ω → ℕ → A} {p : ℕ → A → ℝ}

theorem mass_ext (μ : Ω → ℝ) {a b : Ω → Prop} (h : ∀ ω, a ω ↔ b ω) :
    mass μ a = mass μ b := by
  rw [funext (fun i => propext (h i))]

theorem window_prefix (H : ProductLaw μ t p) (e : Ω → Prop) (w : ℕ → A)
    (k j : ℕ) (he : uses t e j) :
    mass μ (fun ω => e ω ∧ occurs t w k j ω) = mass μ e * window p w k j := by
  induction k with
  | zero =>
    simp [occurs, window]
  | succ k ih =>
    have h : uses t (fun ω => e ω ∧ occurs t w k j ω) (j+k) := by
      intro a b hab
      refine and_congr (he a b (fun i hi => hab i (by omega))) ?_
      unfold occurs
      exact forall_congr' (fun i => forall_congr' (fun hi => by rw [hab (j+i) (by omega)]))
    have split : mass μ (fun ω => e ω ∧ occurs t w (k+1) j ω) =
        mass μ (fun ω => (e ω ∧ occurs t w k j ω) ∧ t ω (j+k) = w k) := by
      apply mass_ext
      intro a
      constructor
      · rintro ⟨a₁, a₂⟩
        exact ⟨⟨a₁, fun i hi => a₂ i (by omega)⟩, a₂ k (by omega)⟩
      · rintro ⟨⟨a₁,a₂⟩,a₃⟩
        refine ⟨a₁, ?_⟩
        intro i hi
        by_cases hi' : i = k
        · exact hi'.symm ▸ a₃
        exact a₂ i (by omega)
    rw [split, H _ _ _ h, ih, window, window, prod_range_succ, mul_assoc]

theorem window_mass (H : ProductLaw μ t p) (norm : ∑ ω, μ ω = 1)
    (w : ℕ → A) (k j : ℕ) :
    mass μ (occurs t w k j) = window p w k j := by
  have h := window_prefix H (fun _ => True) w k j (fun _ _ _ => Iff.rfl)
  have ht : mass μ (fun _ => True) = 1 := by simp [mass, norm]
  rw [ht, one_mul] at h
  simpa using h

omit [Fintype Ω] in
/-- A first occurrence is settled as soon as its last mark has been seen. -/
theorem first_uses (w : ℕ → A) (k i n : ℕ) (hi : i+k ≤ n) :
    uses t (first t w k i) n := by
  intro a b hab
  have h (j : ℕ) (hj : j ≤ i) : occurs t w k j a ↔ occurs t w k j b := by
    unfold occurs
    exact forall_congr' (fun u => forall_congr' (fun hu => by rw [hab (j+u) (by omega)]))
  exact and_congr (forall_congr' fun j => forall_congr' fun hj => not_congr (h j (by omega)))
    (h i (le_refl _))

/-- Telescope the unclaimed probability without assuming independence of windows. -/
theorem survival (μ : Ω → ℝ) (t : Ω → ℕ → A) (w : ℕ → A)
    (k n : ℕ) (e : Ω → Prop) :
    mass μ (fun ω => (∀ i, i < n → ¬occurs t w k i ω) ∧ e ω) =
    mass μ e - ∑ i ∈ range n, mass μ (fun ω => first t w k i ω ∧ e ω) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ← sub_sub, ← ih]
    unfold mass
    rw [← sum_sub_distrib]
    apply sum_congr rfl
    intro a _
    have step : (∀ i, i < n+1 → ¬ occurs t w k i a) ↔
        (∀ i, i < n → ¬occurs t w k i a) ∧ ¬occurs t w k n a := by
      constructor
      · exact fun h => ⟨fun i hi => h i (by omega),h n (by omega)⟩
      · rintro ⟨h₁,h₂⟩ i hi
        by_cases h : i = n
        · exact h.symm ▸ h₂
        exact h₁ i (by omega)
    simp only [step,first]
    by_cases a₀ : e a <;> by_cases a₁ : occurs t w k n a <;>
      simp [a₀,a₁]

theorem hit_probability (μ : Ω → ℝ) (t : Ω → ℕ → A) (w : ℕ → A) (k n : ℕ) :
    mass μ (fun ω => ∃ i, i < n ∧ occurs t w k i ω) =
      ∑ i ∈ range n, mass μ (first t w k i) := by
  have h := survival μ t w k n (fun _ => True)
  simp only [and_true] at h
  rw [← sub_sub_cancel (mass μ fun _ => True) (∑ i ∈ range n, mass μ (first t w k i)), ← h]
  unfold mass
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro a _
  by_cases e : ∃ i, i < n ∧ occurs t w k i a
  · obtain ⟨j,hj,hj'⟩ := e
    have hn : ¬(∀ i, i < n → ¬occurs t w k i a) := fun u => u j hj hj'
    rw [if_pos (show ∃ i, i<n ∧ occurs t w k i a from ⟨j,hj,hj'⟩),if_pos trivial, if_neg hn, sub_zero]
  rw [if_neg e, if_pos trivial]
  push_neg at e
  rw [if_pos e, sub_self]

omit [Fintype Ω] in
/-- When two hits overlap, their shared tokens must agree. In that case
checking exactly the unseen suffix is sufficient. -/
theorem shared_window (w : ℕ → A) {k i j : ℕ} (lt : i < j)
    (over : j < i+k) (ω : Ω) (x : occurs t w k i ω) :
    occurs t w k j ω ↔ border w k (j-i) ∧
      occurs t (fun r => w (k-(j-i)+r)) (j-i) (i+k) ω := by
  constructor
  · intro y
    constructor
    · intro u hu
      rw [← x _ hu, show i+(u+(j-i)) = j+u by omega]
      exact y u (by omega)
    · intro r hr
      have h := y (k-(j-i)+r) (by omega)
      rw [show j+(k-(j-i)+r)=i+k+r by omega] at h
      exact h
  · rintro ⟨good,tail⟩ u hu
    by_cases old : u+(j-i)<k
    · rw [← good u old, ← x _ old, show i+(u+(j-i)) = j+u by omega]
    have h := tail (u-(k-(j-i))) (by omega)
    dsimp only at h
    rw [show i+k+(u-(k-(j-i)))=j+u by omega,
      show k-(j-i)+(u-(k-(j-i)))=u by omega] at h
    exact h

theorem overlap_mass (H : ProductLaw μ t p) (w : ℕ → A)
    {k i j : ℕ} (lt : i < j) (over : j < i+k) :
    mass μ (fun ω => first t w k i ω ∧ occurs t w k j ω) =
      if border w k (j-i) then
        mass μ (first t w k i) * window p (fun r => w (k-(j-i)+r)) (j-i) (i+k)
      else 0 := by
  by_cases h : border w k (j-i)
  · rw [if_pos h, ← window_prefix H _ _ _ _ (first_uses w k i _ (le_refl _))]
    apply mass_ext
    intro a
    constructor
    · exact fun ⟨hi,hj⟩ => ⟨hi, ((shared_window w lt over a hi.2).mp hj).2⟩
    exact fun ⟨hi,hj⟩ => ⟨hi,(shared_window w lt over a hi.2).mpr ⟨h,hj⟩⟩
  · rw [if_neg h]
    unfold mass
    apply sum_eq_zero
    intro a _
    exact if_neg (fun ⟨hi,hj⟩ => h ((shared_window w lt over a hi.2).mp hj).1)

/-- Prefix survival times window probability, less at most k-1 compatible
self-overlaps. A single product of marginal complements would be wrong. -/
theorem first_recurrence (H : ProductLaw μ t p) (norm : ∑ ω, μ ω = 1)
    (w : ℕ → A) (k j : ℕ) (hk : 0 < k) :
    mass μ (first t w k j) =
      (1 - ∑ i ∈ range (j+1-k), mass μ (first t w k i)) * window p w k j -
       ∑ i ∈ (range j).filter (fun i => j < i+k),
        if border w k (j-i) then
          mass μ (first t w k i) * window p (fun r => w (k-(j-i)+r)) (j-i) (i+k)
        else 0 := by
  let a : ℕ → ℝ := fun i => mass μ (fun ω => first t w k i ω ∧ occurs t w k j ω)
  have eq : mass μ (first t w k j) = mass μ (occurs t w k j) - ∑ i ∈ range j, a i :=
    survival μ t w k j (occurs t w k j)
  have left : (range j).filter (fun i => ¬j < i+k) = range (j+1-k) := by
    ext i
    simp only [mem_filter,mem_range]
    omega
  have separate : (∑ i ∈ range (j+1-k), a i) =
      (∑ i ∈ range (j+1-k), mass μ (first t w k i)) * window p w k j := by
    rw [sum_mul]
    apply sum_congr rfl
    intro i hi
    rw [mem_range] at hi
    exact window_prefix H _ _ _ _ (first_uses w k i j (by omega))
  have shared := sum_congr (s₁ := (range j).filter (fun i => j < i+k)) rfl
    (fun i hi => overlap_mass H w (mem_range.mp (mem_filter.mp hi).1) (mem_filter.mp hi).2)
  rw [eq, window_mass H norm, ← sum_filter_add_sum_filter_not (range j) (fun i => j < i+k) a,
      left, separate]
  dsimp only [a]
  rw [shared]
  ring

/-- Conversely, when the window position is fixed and the question supplies
several patterns, sum once over distinct patterns. -/
theorem any_word (H : ProductLaw μ t p) (norm : ∑ ω, μ ω = 1)
    (words : ℕ → ℕ → A) (k j : ℕ) (S : Finset ℕ)
    (unique : ∀ a ∈ S, ∀ b ∈ S, (∀ u, u < k → words a u = words b u) → a=b) :
    mass μ (fun ω => ∃ a ∈ S, occurs t (words a) k j ω) =
    ∑ a ∈ S, window p (words a) k j := by
  simp_rw [← window_mass H norm]
  unfold mass
  rw [sum_comm (s := S)]
  apply sum_congr rfl
  intro a _
  by_cases found : ∃ i ∈ S, occurs t (words i) k j a
  · rw [if_pos found]
    obtain ⟨i,hi,hit⟩ := found
    symm
    rw [sum_eq_single_of_mem i hi, if_pos hit]
    intro b hb hbi
    exact if_neg (fun bad => hbi (unique b hb i hi
      (fun u hu => (bad u hu).symm.trans (hit u hu))))
  rw [if_neg found]
  symm
  exact sum_eq_zero (fun b hb => if_neg fun bad => found ⟨b,hb,bad⟩)

/-- The inference gain that follows without assuming attention is linear.
Applied per coordinate this prices *any* pre-attention choice, including
a hard camera decision and a partially averaged input. -/
theorem input_cost (μ x : Ω → ℝ) (norm : ∑ ω, μ ω = 1) (a b : ℝ)
    (expected : ∑ ω, μ ω * x ω = b) :
    ∑ ω, μ ω * (x ω - a)^2 =
    (∑ ω, μ ω * (x ω - b)^2) + (a-b)^2 := by
  calc
    _ = ∑ ω, (μ ω * (x ω - b)^2 + μ ω * (a^2-b^2) + μ ω*x ω*(2*(b-a))) := by
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [sum_add_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, norm, expected]
      ring

theorem input_optimal (μ x : Ω → ℝ) (norm : ∑ ω, μ ω = 1) (a b : ℝ)
    (expected : ∑ ω, μ ω * x ω = b) :
    (∑ ω, μ ω * (x ω - b)^2) ≤ ∑ ω, μ ω * (x ω - a)^2 := by
  rw [input_cost μ x norm a b expected]
  exact le_add_of_nonneg_right (sq_nonneg _)

end IlmTheory.VisualRuns
end
