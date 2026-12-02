import Mathlib

namespace PooledClauseRoles
open scoped BigOperators

variable {Word State : Type*} [Fintype State]

/-- Sum over every hidden-state path consistent with the observed words. In the
pooled reader, `a w i` is the common destination probability of state `i`
times its emission probability for `w`. EOS has the same weight after every
state and at BOS. The terminal payoff selects the event on the whole path. -/
def paths (a : Word → State → ℝ) (eos : ℝ) :
    List Word → (List State → ℝ) → ℝ
  | [], pay => eos * pay []
  | w :: ws, pay => ∑ i, a w i * paths a eos ws (fun tail => pay (i :: tail))

def absent (role : State → Bool) (ss : List State) : ℝ :=
  if ss.any role then 0 else 1

def both (s f : State → Bool) (ss : List State) : ℝ :=
  if ss.any s && ss.any f then 1 else 0

variable (a : Word → State → ℝ) (eos : ℝ)

def kept (r : State → Bool) (w : Word) : ℝ := ∑ i, if r i then 0 else a w i

def total (w : Word) : ℝ := ∑ i, a w i

/-- Posterior probability that the state at this word lacks the given role. -/
noncomputable def miss (r : State → Bool) (w : Word) : ℝ := kept a r w / total a w

noncomputable def posterior (s f : State → Bool) (ws : List Word) : ℝ :=
  paths a eos ws (both s f) / paths a eos ws (fun _ => 1)

private theorem paths_zero (ws : List Word) : paths a eos ws (fun _ => 0) = 0 := by
  induction ws with
  | nil => simp [paths]
  | cons w ws ih => simp [paths, ih]

theorem absent_mass (r : State → Bool) (ws : List Word) :
    paths a eos ws (absent r) = eos * (ws.map (kept a r)).prod := by
  induction ws with
  | nil => simp [paths, absent]
  | cons w ws ih =>
    have step (i : State) :
        paths a eos ws (fun tail => absent r (i :: tail)) =
        if r i then 0 else paths a eos ws (absent r) := by
      have hi : (fun tail => absent r (i :: tail)) =
          (if r i then fun _ => 0 else absent r) := by
        funext tail
        cases h : r i <;> simp [absent, h]
      rw [hi]
      cases h : r i <;> simp [h, paths_zero]
    simp only [paths, step, ih, List.map_cons, List.prod_cons, kept, Finset.sum_mul,
      mul_left_comm eos]
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    cases h : r i <;> simp [h]
    ring

private theorem total_mass (ws : List Word) :
    paths a eos ws (fun _ => 1) = eos * (ws.map (total a)).prod := by
  induction ws with
  | nil => simp [paths]
  | cons w ws ih =>
    simp only [paths, ih, List.map_cons, List.prod_cons, total, Finset.sum_mul, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring

private theorem linear_ie (ws : List Word) (u v x y : List State → ℝ) :
    paths a eos ws (fun p => u p - v p - x p + y p) =
      paths a eos ws u - paths a eos ws v - paths a eos ws x + paths a eos ws y := by
  induction ws generalizing u v x y with
  | nil => simp [paths, mul_sub, mul_add]
  | cons w ws ih =>
    simp only [paths]
    simp_rw [ih (fun t => u (_ :: t)) (fun t => v (_ :: t))
      (fun t => x (_ :: t)) (fun t => y (_ :: t))]
    simp only [mul_sub, mul_add, Finset.sum_add_distrib, Finset.sum_sub_distrib]

omit [Fintype State] in
private theorem any_union (s f : State → Bool) (ss : List State) :
    ss.any (fun i => s i || f i) = (ss.any s || ss.any f) := by
  induction ss with
  | nil => rfl
  | cons i ss ih => simp [List.any_cons, ih, Bool.or_assoc, Bool.or_left_comm]

omit [Fintype State] in
private theorem both_payoff (s f : State → Bool) :
    both s f = fun ss => 1 - absent s ss - absent f ss + absent (fun i => s i || f i) ss := by
  funext ss
  simp only [both, absent, any_union]
  cases ss.any s <;> cases ss.any f <;> norm_num

private theorem prod_ratio (g z : Word → ℝ) (ws : List Word) :
    (ws.map (fun w => g w / z w)).prod = (ws.map g).prod / (ws.map z).prod := by
  induction ws with
  | nil => simp
  | cons w ws ih => simp [ih, div_mul_div_comm]

/-- EOS and all word evidence are present in the denominator. Their positivity
holds for every class under the registered additive smoothing. -/
theorem posterior_identity (s f : State → Bool) (ws : List Word)
    (he : 0 < eos) (hz : ∀ w, 0 < total a w) :
    posterior a eos s f ws =
      1 - (ws.map (miss a s)).prod - (ws.map (miss a f)).prod
        + (ws.map (miss a (fun i => s i || f i))).prod := by
  have pos : 0 < (ws.map (total a)).prod := by
    induction ws with
    | nil => simp
    | cons w ws ih => simpa using mul_pos (hz w) ih
  rw [posterior, both_payoff, linear_ie, total_mass]
  have ratio (r : State → Bool) : (ws.map (miss a r)).prod =
      (ws.map (kept a r)).prod / (ws.map (total a)).prod := prod_ratio _ _ ws
  simp only [absent_mass, ratio, add_div, sub_div,
    div_self (mul_pos he pos).ne', mul_div_mul_left _ _ he.ne']

/-- Any permutation, including reversal and exchanges of repeated word images. -/
theorem posterior_perm (s f : State → Bool) {xs ys : List Word} (h : xs.Perm ys)
    (he : 0 < eos) (hz : ∀ w, 0 < total a w) :
    posterior a eos s f xs = posterior a eos s f ys := by
  simp only [posterior_identity a eos s f _ he hz]
  rw [(h.map (miss a s)).prod_eq, (h.map (miss a f)).prod_eq,
      (h.map (miss a (fun i => s i || f i))).prod_eq]

#print axioms posterior_identity
#print axioms posterior_perm
end PooledClauseRoles
