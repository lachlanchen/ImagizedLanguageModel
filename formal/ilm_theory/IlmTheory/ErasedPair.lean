import IlmTheory.OrderedBlock
import IlmTheory.Free
import IlmTheory.Graph

/-! # Decisions for two adjacent erased signs

Fix the surviving source image. The reference law is over ordered pairs of
native signs. Count one success for both signs together, or count each sign
separately. These losses can select different answers even with exact scores.
-/

namespace IlmTheory.ErasedPair

open Finset
open scoped BigOperators

variable {A B : Type*} [Fintype A] [Fintype B]

def leftMass (p : A → B → ℝ) (a : A) := ∑ b, p a b
def rightMass (p : A → B → ℝ) (b : B) := ∑ a, p a b

/-- A weak maximum allows every deterministic tie convention. -/
def Best {Y : Type*} (s : Y → ℝ) (y : Y) := ∀ z, s z ≤ s y

/-- Exact-pair risk and expected number of correct signs, computed from the
same conditional joint law. -/
theorem pair_and_sign_credit [DecidableEq A] [DecidableEq B] (p : A → B → ℝ)
    (total : ∑ a, ∑ b, p a b = 1) (i : A) (j : B) :
    (∑ a, ∑ b, if (a,b) = (i,j) then 0 else p a b) = 1 - p i j ∧
    (∑ a, ∑ b, ((if a = i then p a b else 0) + (if b = j then p a b else 0))) =
      leftMass p i + rightMass p j := by
  constructor
  · have split : (∑ a, ∑ b, if (a,b) = (i,j) then 0 else p a b) +
        (∑ a, ∑ b, if (a,b) = (i,j) then p a b else 0) = 1 := by
      rw [← total, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro a _
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro b _
      split_ifs <;> simp
    have point : (∑ a, ∑ b, if (a,b) = (i,j) then p a b else 0) = p i j := by
      calc
        _ = ∑ a, if a = i then p a j else 0 := by
          apply sum_congr rfl
          intro a _
          by_cases h : a = i <;> simp [Prod.mk.injEq,h]
        _ = p i j := by simp
    linarith
  · have h (a : A) : (∑ b, if a = i then p a b else 0) = if a = i then leftMass p a else 0 := by
      by_cases eq : a = i <;> simp [eq,leftMass]
    simp [Finset.sum_add_distrib,h,rightMass]

theorem optimal_sign_credit_iff (p : A → B → ℝ) (i : A) (j : B) :
    Best (fun z : A × B => leftMass p z.1 + rightMass p z.2) (i,j) ↔
    Best (leftMass p) i ∧ Best (rightMass p) j := by
  constructor
  · intro h
    exact ⟨fun a => le_of_add_le_add_right (h (a,j)),fun b => le_of_add_le_add_left (h (i,b))⟩
  · rintro ⟨hl,hr⟩ ⟨a,b⟩
    exact add_le_add (hl a) (hr b)

def independentMass (p : A → B → ℝ) (z : A × B) := leftMass p z.1 * rightMass p z.2

def interaction (p : A → B → ℝ) (z : A × B) := p z.1 z.2 - independentMass p z

theorem marginal_product_best (p : A → B → ℝ) (hp : ∀ a b, 0 ≤ p a b) (i : A) (j : B)
    (hl : Best (leftMass p) i) (hr : Best (rightMass p) j) :
    Best (independentMass p) (i,j) := by
  rintro ⟨a,b⟩
  exact mul_le_mul (hl a) (hr b) (sum_nonneg fun _ _ => hp _ _) (sum_nonneg fun _ _ => hp _ _)

/-- In particular apply this to the pair of marginal modes. Independence
suffices, and dependence is allowed up to the product-mass lead over each rival. -/
theorem marginal_pair_map_iff (p : A → B → ℝ) (m : A × B) :
    Best (fun z : A × B => p z.1 z.2) m ↔
    ∀ z, interaction p z - interaction p m ≤ independentMass p m - independentMass p z := by
  unfold Best interaction
  constructor <;> intro h z <;> specialize h z <;> linarith

/-- A pair with more than half the mass forces both unique marginal modes.
Thus even for a non-independent law the excess exact-pair risk of *any* pair
of marginal modes is at most one half. -/
theorem marginal_pair_regret_le_half [DecidableEq A] [DecidableEq B]
    (p : A → B → ℝ) (hp : ∀ a b, 0 ≤ p a b) (total : ∑ a, ∑ b, p a b = 1)
    (i : A) (j : B) (hl : Best (leftMass p) i) (hr : Best (rightMass p) j) (a : A) (b : B) :
    p a b - p i j ≤ 1/2 := by
  by_contra! h
  have heavy : 1/2 < p a b := by linarith [hp i j]
  have hL : 1/2 < leftMass p a := heavy.trans_le (single_le_sum (fun t _ => hp a t) (mem_univ b))
  have hR : 1/2 < rightMass p b := heavy.trans_le (single_le_sum (fun t _ => hp t b) (mem_univ a))
  have heq : i = a := by
    by_contra ne
    exact (not_lt_of_ge (hl a)) (Free.minority_lt (leftMass p)
      (fun _ => sum_nonneg fun _ _ => hp _ _) total a i ne hL)
  have sumR : ∑ t, rightMass p t = 1 := by
    unfold rightMass
    rw [sum_comm]; exact total
  have heq' : j = b := by
    by_contra ne
    exact (not_lt_of_ge (hr b)) (Free.minority_lt (rightMass p)
      (fun _ => sum_nonneg fun _ _ => hp _ _) sumR b j ne hR)
  subst i; subst j; linarith

/-- Three possible first signs, two possible second signs. The marginal
winners are unique; their combination has zero mass. -/
noncomputable def sparseLaw (ε : ℝ) (a : Fin 3) (b : Bool) : ℝ :=
  if a.val = 0 then (if b then 1/2 - ε else 0)
  else (if b then 0 else 1/4 + ε/2)

theorem half_regret_sharp (ε : ℝ) (he : 0 < ε) (small : ε < 1/6) :
    let p := sparseLaw ε
    (∀ a b, 0 ≤ p a b) ∧ (∑ a, ∑ b, p a b) = 1 ∧
    (∀ a ≠ 0, leftMass p a < leftMass p 0) ∧ rightMass p true < rightMass p false ∧
    Best (fun z : Fin 3 × Bool => p z.1 z.2) (0,true) ∧
    p 0 false = 0 ∧ p 0 true - p 0 false = 1/2 - ε := by
  dsimp only
  refine ⟨?_,?_,?_,?_,?_,?_,?_⟩
  · intro a b; fin_cases a <;> cases b <;> norm_num [sparseLaw] <;> linarith
  · norm_num [Fin.sum_univ_succ, sparseLaw, Fin.val_succ]; ring
  · intro a ha; fin_cases a <;> norm_num [leftMass,sparseLaw] at * <;> linarith
  · norm_num [rightMass,Fin.sum_univ_succ,sparseLaw,Fin.val_succ]; linarith
  · rintro ⟨a,b⟩; fin_cases a <;> cases b <;> norm_num [sparseLaw] <;> linarith
  · norm_num [sparseLaw]
  · norm_num [sparseLaw]

/-- The actual second head has 16 compatibility coordinates for each sign.
The two positions can choose the same FIT address. -/
noncomputable def coupledRow (v : B → ℝ) (l : A → Fin 16 → ℝ) (r : B → Fin 16 → ℝ)
    (a : A) (b : B) := v b + ∑ k, l a k * r b k

noncomputable def pairMass (u : A → ℝ) (v : A → B → ℝ) (a : A) (b : B) :=
  Attention.weight u a * Attention.weight (v a) b

/-- Each conditional row normalizes separately over the entire second
alphabet. The marginal on the first sign is exactly its softmax. -/
theorem motor_rows_sum [Nonempty A] [Nonempty B] (u : A → ℝ) (v : A → B → ℝ) :
    (∀ a, leftMass (pairMass u v) a = Attention.weight u a) ∧
    (∑ a, ∑ b, pairMass u v a b) = 1 := by
  have rows (a : A) : (∑ b, pairMass u v a b) = Attention.weight u a := by
    simp [pairMass, ← mul_sum, Attention.weight_sum]
  exact ⟨rows,by simp_rw [rows]; exact Attention.weight_sum u⟩

noncomputable def logPartition {Y : Type*} [Fintype Y] (s : Y → ℝ) := Real.log (∑ y, Real.exp (s y))

/-- The first partition is common; the second partition depends on the first
choice and must survive comparisons between different rows. -/
theorem motor_log_pair [Nonempty A] [Nonempty B] (u : A → ℝ) (v : A → B → ℝ) (a : A) (b : B) :
    Real.log (pairMass u v a b) =
      (u a + v a b - logPartition (v a)) - logPartition u := by
  have p₁ : 0 < ∑ x, Real.exp (u x) := sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
  have p₂ : 0 < ∑ y, Real.exp (v a y) := sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
  rw [pairMass, Real.log_mul (Attention.weight_pos ..).ne' (Attention.weight_pos ..).ne']
  simp only [Attention.weight, Real.log_div (Real.exp_pos _).ne' p₁.ne',
    Real.log_div (Real.exp_pos _).ne' p₂.ne', Real.log_exp, logPartition]
  ring

/-- The interaction in log odds is the dot product of the two embedding
contrasts. Both unary heads and both levels of normalization cancel. -/
theorem motor_cross_odds [Nonempty A] [Nonempty B] (u : A → ℝ) (v : B → ℝ)
    (l : A → Fin 16 → ℝ) (r : B → Fin 16 → ℝ) (a c : A) (b d : B) :
    let logP := fun i j => Real.log (pairMass u (coupledRow v l r) i j)
    (logP a b - logP a d) - (logP c b - logP c d) =
      ∑ k, (l a k - l c k) * (r b k - r d k) := by
  simp only [motor_log_pair,coupledRow,sub_mul,mul_sub,sum_sub_distrib]
  ring

/-- First and second signs under this motor are independent exactly when all
crossed embedding contrasts vanish. Whole tables can be nonzero in this case. -/
theorem motor_independent_iff [Nonempty A] [Nonempty B] (u : A → ℝ) (v : B → ℝ)
    (l : A → Fin 16 → ℝ) (r : B → Fin 16 → ℝ) :
    let p := pairMass u (coupledRow v l r)
    (∀ a b, p a b = leftMass p a * rightMass p b) ↔
    ∀ a c b d, (∑ k, (l a k - l c k) * (r b k - r d k)) = 0 := by
  dsimp only
  let h := coupledRow v l r
  have rows := (motor_rows_sum u h).1
  constructor
  · intro factor a c b d
    have hp (x : A) (y : B) : 0 < pairMass u h x y := mul_pos (Attention.weight_pos ..) (Attention.weight_pos ..)
    have pl (x : A) : 0 < leftMass (pairMass u h) x := by rw [rows]; exact Attention.weight_pos ..
    have pr (y : B) : 0 < rightMass (pairMass u h) y := sum_pos (fun x _ => hp x y) univ_nonempty
    have logs (x : A) (y : B) : Real.log (pairMass u h x y) =
        Real.log (leftMass (pairMass u h) x) + Real.log (rightMass (pairMass u h) y) := by
      rw [factor x y,Real.log_mul (pl x).ne' (pr y).ne']
    rw [← motor_cross_odds u v l r]
    change (Real.log (pairMass u h a b) - _) - (_ - _) = 0
    simp only [logs]
    ring
  · intro zero a b
    have eq (c : A) : Attention.weight (h c) b = Attention.weight (h a) b := by
      have shift : h c = fun y => h a y + (h c b - h a b) := by
        funext y
        have hz := zero c a y b
        simp only [sub_mul,mul_sub,sum_sub_distrib] at hz
        dsimp [h,coupledRow]
        linarith
      rw [shift,Attention.weight_shift]
    have rm : rightMass (pairMass u h) b = Attention.weight (h a) b := by
      unfold rightMass pairMass
      calc
        _ = ∑ c, Attention.weight u c * Attention.weight (h a) b := by
          apply sum_congr rfl; intro c _; rw [eq c]
        _ = _ := by rw [← sum_mul,Attention.weight_sum,one_mul]
    change pairMass u h a b = leftMass (pairMass u h) a * rightMass (pairMass u h) b
    rw [rows,rm]; rfl

/-- Test any proposed pair, in particular the pair of marginal modes. Its
second sign must maximize the given conditional row, and that row must win on
first logit plus its largest *normalized* second log-probability. -/
theorem row_peak_map_iff [Nonempty A] [Nonempty B] (u : A → ℝ) (v : A → B → ℝ)
    (winner : A → B) (hw : ∀ a, Best (v a) (winner a)) (i : A) (j : B) :
    Best (fun z : A × B => pairMass u v z.1 z.2) (i,j) ↔
    Best (v i) j ∧ Best (fun a => u a + v a (winner a) - logPartition (v a)) i := by
  have cmp (a : A) (b : B) (c : A) (d : B) :
      pairMass u v a b ≤ pairMass u v c d ↔
      u a + v a b - logPartition (v a) ≤ u c + v c d - logPartition (v c) := by
    have pos (x : A) (y : B) : 0 < pairMass u v x y := mul_pos (Attention.weight_pos ..) (Attention.weight_pos ..)
    rw [← Real.log_le_log_iff (pos ..) (pos ..),motor_log_pair,motor_log_pair]
    exact sub_le_sub_iff_right _
  constructor
  · intro best
    have row : Best (v i) j := by
      intro b
      have := (cmp ..).1 (best (i,b)); linarith
    have same := le_antisymm (row (winner i)) (hw i j)
    exact ⟨row, fun a => by dsimp only; rw [same]; exact (cmp ..).1 (best (a,winner a))⟩
  · rintro ⟨row,peak⟩ ⟨a,b⟩
    apply (cmp ..).2
    have h₁ := hw a b
    have h₂ := peak a
    have h₃ := row (winner i)
    dsimp only at h₂
    linarith

/-- Excess exact-match risk under a positive reference law when the predicted
pair score maximizes an approximate log mass. D bounds oscillation of score
error, so a shared intercept has no effect. -/
theorem logscore_pair_regret {Y : Type*} [Fintype Y] [Nonempty Y] [DecidableEq Y]
    (p s : Y → ℝ) (positive : ∀ y, 0 < p y) (total : ∑ y, p y = 1)
    (j : Y) (best : Best s j) (D : ℝ)
    (err : OrderedBlock.oscillation (fun y => s y - Real.log (p y)) ≤ D) (i : Y) :
    p i ≤ Real.exp D * p j ∧ p i - p j ≤ (Real.exp D - 1) / (Real.exp D + 1) := by
  have diff := (OrderedBlock.oscillation_le_iff _ _).1 err
  have gap : Real.log (p i) ≤ D + Real.log (p j) := by
    have h := diff i j; linarith [best i]
  have ratio := Real.exp_le_exp.mpr gap
  rw [Real.exp_add, Real.exp_log (positive i), Real.exp_log (positive j)] at ratio
  refine ⟨ratio,?_⟩
  have hd : 0 ≤ D := by have := diff j j; simpa using this
  have hE : 1 ≤ Real.exp D := Real.one_le_exp hd
  apply (le_div_iff₀ (by positivity)).2
  by_cases eq : i = j
  · subst i; simp; linarith
  · have two : p i + p j ≤ 1 := by
      rw [← total, ← sum_pair eq]
      exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun y _ _ => (positive y).le)
    calc
      _ ≤ (Real.exp D - 1) * (p i + p j) := by nlinarith [ratio]
      _ ≤ (Real.exp D - 1) * 1 := mul_le_mul_of_nonneg_left two (sub_nonneg.mpr hE)
      _ = _ := mul_one _

theorem uniform_logscore_oscillation {Y : Type*} [Fintype Y] [Nonempty Y]
    (truth score : Y → ℝ) (offset ε : ℝ) (h : ∀ y, |score y - truth y - offset| ≤ ε) :
    OrderedBlock.oscillation (fun y => score y - truth y) ≤ 2*ε := by
  apply (OrderedBlock.oscillation_le_iff _ _).2
  intro i j
  linarith [(abs_le.mp (h i)).1,(abs_le.mp (h j)).2]

section Observations

variable {I O K S : Type*} [Fintype I] [Fintype O] [Fintype K] [Nonempty K]
    [DecidableEq O] [DecidableEq K] [DecidableEq S]

/-- A missing FIT label gives an empty accepted set. A novel combination of
two addressed labels remains legal. -/
def availablePairs (ink : K → S) (target : I → S × S) (i : I) : Finset (K × K) :=
  univ.filter fun z => (ink z.1, ink z.2) = target i

/-- The maximum achievable exact count sums the largest addressable pair
count within each visible-source class. Unknowns stay in the denominator.
Different full contexts with identical surviving ink share one decision. -/
theorem source_pair_ceiling (observe : I → O) (ink : K → S) (target : I → S × S) :
    let ok := availablePairs ink target
    let bound := ∑ o, Graph.classBest observe ok o
    (∀ reader, Graph.successes observe ok reader ≤ bound) ∧
    (∃ reader, Graph.successes observe ok reader = bound) ∧
    bound ≤ (univ.filter fun i => (ok i).Nonempty).card := by
  dsimp only
  obtain ⟨f,hf⟩ := Graph.ceiling_attained observe (availablePairs ink target)
  refine ⟨Graph.successes_le_ceiling observe _, ⟨f,hf⟩,?_⟩
  rw [← hf]
  apply card_le_card
  intro i hi
  obtain ⟨_,hm⟩ := mem_filter.mp hi
  exact mem_filter.mpr ⟨mem_univ _,_,hm⟩

end Observations

end IlmTheory.ErasedPair
