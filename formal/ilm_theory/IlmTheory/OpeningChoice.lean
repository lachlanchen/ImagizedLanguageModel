import IlmTheory.Routes

/-!
# What a pictured opening can identify

Fix the source, cut and resume. An action renders a surface of ordered word images.
An earlier source address and a bank address may render exactly the same surface.
-/

namespace IlmTheory.OpeningChoice

open Finset
open IlmTheory.Routes (endpointMass marginal)
open scoped BigOperators

/-- The two action families contribute additively, including every alias in each family.
The weights here are already joint action weights (including any family gate). -/
theorem copy_bank_surface {C B S : Type*} [Fintype C] [Fintype B] [DecidableEq S]
    (wc : C → ℝ) (wb : B → ℝ) (copy : C → S) (bank : B → S) (y : S) :
    endpointMass (Sum.elim wc wb) (Sum.elim copy bank) y =
      endpointMass wc copy y + endpointMass wb bank y := by
  simp [endpointMass, Fintype.sum_sum_type]

/-- Softmax action logits give the sum of matching exponentials divided by the
partition function over *all* legal actions. -/
theorem softmax_surface {A S : Type*} [Fintype A] [DecidableEq S]
    (logit : A → ℝ) (render : A → S) (y : S) :
    endpointMass (fun a => Real.exp (logit a) / ∑ b, Real.exp (logit b)) render y =
      (∑ a, if render a = y then Real.exp (logit a) else 0) / ∑ b, Real.exp (logit b) := by
  unfold endpointMass
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun a _ => by split_ifs <;> simp

/-- Knowing every surface probability determines the mean of an action statistic
under every stochastic router exactly when that statistic is constant on each fibre.
Take the statistic to be the indicator of copying, or of choosing a particular offset. -/
theorem statistic_identifiable_iff {A S : Type*} [Fintype A] [Fintype S] [DecidableEq S]
    (render : A → S) (f : A → ℝ) :
    (∀ w v : A → ℝ, (∀ a, 0 ≤ w a) → ∑ a, w a = 1 →
      (∀ a, 0 ≤ v a) → ∑ a, v a = 1 →
      (∀ y, endpointMass w render y = endpointMass v render y) →
      ∑ a, w a * f a = ∑ a, v a * f a) ↔
    ∀ a b, render a = render b → f a = f b := by
  classical
  constructor
  · intro ident a b hab
    let point (k i : A) : ℝ := if i = k then 1 else 0
    have mass (k : A) (y : S) :
        endpointMass (point k) render y = if render k = y then 1 else 0 := by
      unfold endpointMass
      rw [Finset.sum_eq_single k]
      · simp [point]
      · intro i _ hik
        simp [point, hik]
      · simp
    have pos (k i : A) : 0 ≤ point k i := by dsimp [point]; split_ifs <;> norm_num
    have norm (k : A) : ∑ i, point k i = 1 := by simp [point]
    have eq := ident (point a) (point b) (pos a) (norm a) (pos b) (norm b)
      (fun y => by rw [mass, mass, hab])
    simpa [point, ite_mul] using eq
  · intro constant w v _ _ _ _ h
    let g (y : S) : ℝ := if p : ∃ a, render a = y then f p.choose else 0
    have factor (a : A) : g (render a) = f a := by
      have p : ∃ b, render b = render a := ⟨a, rfl⟩
      simp only [g, dif_pos p]
      exact constant _ _ p.choose_spec
    have eq := Routes.same_endpoint_mass_same_marginal w v render (fun y (_ : Unit) => g y) h ()
    simpa [marginal, factor] using eq

/-- On the fixed observations, each mixed page can be assigned either of its
two matching families. Every integer between the two reported copy counts is attained. -/
theorem feasible_copy_count {I : Type*} [DecidableEq I]
    (onlyCopy both : Finset I) (h : Disjoint onlyCopy both) (n : ℕ) :
    (∃ picked ⊆ both, (onlyCopy ∪ picked).card = n) ↔
      onlyCopy.card ≤ n ∧ n ≤ onlyCopy.card + both.card := by
  constructor
  · rintro ⟨s, hs, rfl⟩
    rw [Finset.card_union_of_disjoint (h.mono_right hs)]
    have := Finset.card_le_card hs
    omega
  · rintro ⟨lo, hi⟩
    obtain ⟨s, hs, size⟩ := Finset.exists_subset_card_eq (s := both) (n := n - onlyCopy.card) (by omega)
    exact ⟨s, hs, by rw [Finset.card_union_of_disjoint (h.mono_right hs), size]; omega⟩

/-- At the top-four start cutoff, dropping starts without renormalizing can only
decrease a surface score. Its deficit is at most the discarded copy-start mass.
Each q is the conditional probability of ends at this start rendering the surface. -/
theorem screened_copy_deficit {I : Type*} [DecidableEq I]
    (kept allStarts : Finset I) (h : kept ⊆ allStarts) (w q : I → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) :
    let deficit := (∑ i ∈ allStarts, w i * q i) - ∑ i ∈ kept, w i * q i
    0 ≤ deficit ∧ deficit ≤ ∑ i ∈ allStarts \ kept, w i := by
  dsimp only
  have split := Finset.sum_sdiff (f := fun i => w i * q i) h
  rw [← split, add_sub_cancel_right]
  exact ⟨Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (hq i).1),
    Finset.sum_le_sum (fun i _ => by simpa using mul_le_mul_of_nonneg_left (hq i).2 (hw i))⟩

/-- If only retained edit endpoints enter the conditional likelihood, a common
probability of attempting an edit cancels. This objective alone cannot identify
the complementary abstention probability, even with exact surface labels. -/
theorem attempt_scale_cancels {Y : Type*} (retained : Finset Y) (q : Y → ℝ)
    (y : Y) (attempt : ℝ) (positive : 0 < attempt) :
    (attempt * q y) / (∑ z ∈ retained, attempt * q z) =
      q y / (∑ z ∈ retained, q z) := by
  rw [← Finset.mul_sum, mul_div_mul_left _ _ positive.ne']

/-- On any selected panel, a writer with a restricted repertoire must abstain
or miss the exact target on every page outside that repertoire's support.
With no abstentions this lower-bounds wrong outputs on the same denominator. -/
theorem missing_le_abstained_add_wrong {I Y : Type*} [DecidableEq I] [DecidableEq Y]
    (selected support : Finset I) (target : I → Y) (prediction : I → Option Y)
    (sound : ∀ i ∈ selected, prediction i = some (target i) → i ∈ support) :
    (selected \ support).card ≤ (selected.filter fun i => prediction i = none).card +
      (selected.filter fun i => prediction i ≠ none ∧ prediction i ≠ some (target i)).card := by
  apply le_trans (Finset.card_le_card ?_) (Finset.card_union_le _ _)
  intro i hi
  obtain ⟨hs, missing⟩ := Finset.mem_sdiff.mp hi
  by_cases abstain : prediction i = none
  · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨hs, abstain⟩)
  · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨hs, abstain, fun ok => missing (sound i hs ok)⟩)

end IlmTheory.OpeningChoice
