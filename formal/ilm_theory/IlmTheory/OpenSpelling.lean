import Mathlib

/-! # Exact omitted-candidate envelope for the open-spelling count estimator

Each observed view supplies nonnegative counts and pseudocounts proportional
to the preceding distribution. Only the baseline survives outside all postings.
The context join and its lemma marginal have different omitted candidates.
-/

namespace IlmTheory.OpenSpelling

open Finset

/-- A level in the ordered spelling chain; a skipped width is (1,0). -/
structure Stage (A : Type) where
  keep : ℝ
  extra : A → ℝ

def update (s : Stage A) (p : A → ℝ) (a : A) := s.keep * p a + s.extra a

/-- Expansion of the normalized mixture with pseudocount k and unnormalized
query weights w. The empty-view case in the estimator skips this update. -/
theorem smoothed_count_affine (views : Finset V) (w n c : V → ℝ) (k p : ℝ) :
    (∑ v ∈ views, w v * ((c v + k * p) / (n v + k))) / (∑ v ∈ views, w v) =
    ((∑ v ∈ views, w v * (k / (n v + k))) / (∑ v ∈ views, w v)) * p +
    (∑ v ∈ views, w v * (c v / (n v + k))) / (∑ v ∈ views, w v) := by
  have term (v : V) : w v * ((c v + k * p) / (n v + k)) =
      w v * (k / (n v + k)) * p + w v * (c v / (n v + k)) := by ring
  simp_rw [term]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul]
  ring

def chain (p : A → ℝ) : List (Stage A) → A → ℝ
  | [] => p
  | s :: ss => chain (update s p) ss

def retention : List (Stage A) → ℝ
  | [] => 1
  | s :: ss => retention ss * s.keep

def surplus : List (Stage A) → A → ℝ
  | [], _ => 0
  | s :: ss, a => retention ss * s.extra a + surplus ss a

/-- All recursive pseudocount backoffs compile to one prior coefficient and
one sparse posting sum, even when the levels have different total counts. -/
theorem spelling_chain_affine (p : A → ℝ) (ss : List (Stage A)) (a : A) :
    chain p ss a = retention ss * p a + surplus ss a := by
  induction ss generalizing p with
  | nil => simp [chain, retention, surplus]
  | cons s ss ih => rw [chain, ih]; simp [update, retention, surplus]; ring

theorem surplus_zero_off_postings (ss : List (Stage A)) (a : A)
    (absent : ∀ s ∈ ss, s.extra a = 0) : surplus ss a = 0 := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    simp [surplus, absent s (by simp), ih (fun t ht => absent t (by simp [ht]))]

/-- The square-root context join has a cancellation-free positive increment.
Here p is the tuple prior, k and m are the two retained prior coefficients,
and b,d are the spelling and context posting surpluses. -/
theorem geometric_join_increment (p k m b d : ℝ) (hp : 0 < p) (hm : 0 < m) (hd : 0 ≤ d) :
    (k*p + b) * Real.sqrt (m + d / p) =
      k * Real.sqrt m * p + b * Real.sqrt (m + d / p) +
      k * d / (Real.sqrt (m + d / p) + Real.sqrt m) := by
  have hx : 0 ≤ m + d / p := by positivity
  have hs : 0 < Real.sqrt (m + d / p) + Real.sqrt m := by positivity
  have diff : (Real.sqrt (m + d/p) - Real.sqrt m) *
      (Real.sqrt (m + d/p) + Real.sqrt m) = d / p := by
    nlinarith only [Real.sq_sqrt hx, Real.sq_sqrt hm.le]
  set x := Real.sqrt (m + d/p)
  set y := Real.sqrt m
  have prod := (eq_div_iff hp.ne').mp diff
  field_simp only [ne_of_gt hs]
  rw [← prod]
  ring

/-- The increment never penalizes a tuple. This justifies adding only positive
mass to precomputed prior totals of partially touched lemma fibers. -/
theorem joined_score_ge_prior_floor (p k m b d : ℝ) (hp : 0 < p) (hk : 0 ≤ k)
    (hm : 0 < m) (hb : 0 ≤ b) (hd : 0 ≤ d) :
    k * Real.sqrt m * p ≤ (k*p+b) * Real.sqrt (m + d/p) := by
  rw [geometric_join_increment p k m b d hp hm hd]
  have x : 0 ≤ b * Real.sqrt (m + d / p) := by positivity
  have y : 0 ≤ k * d / (Real.sqrt (m + d/p) + Real.sqrt m) := by positivity
  linarith

/-- When all postings miss an analysis its unnormalized score is exactly a
common positive scale times its prior. -/
theorem unposted_join_exact (p : A → ℝ) (ss : List (Stage A)) (a : A) (m d : ℝ)
    (absent : ∀ s ∈ ss, s.extra a = 0) (ctx : d = 0) :
    chain p ss a * Real.sqrt (m + d / p a) = (retention ss * Real.sqrt m) * p a := by
  rw [spelling_chain_affine, surplus_zero_off_postings ss a absent, ctx]
  simp; ring

/-- Every tuple of a partly touched lemma contributes its prior. Only the sparse
increments have to be visited after the lemma priors have been tabulated. -/
theorem lemma_mass_sparse [DecidableEq A] (fiber touched : Finset A)
    (prior delta : A → ℝ) (base : ℝ) (off : ∀ a ∉ touched, delta a = 0) :
    (∑ a ∈ fiber, (base * prior a + delta a)) =
      base * (∑ a ∈ fiber, prior a) + ∑ a ∈ fiber ∩ touched, delta a := by
  rw [Finset.sum_add_distrib, Finset.mul_sum]
  congr 1
  symm
  apply Finset.sum_subset (Finset.inter_subset_left)
  intro a ha hab
  exact off a (fun h => hab (Finset.mem_inter.mpr ⟨ha,h⟩))

/-- Weak winner relation with the motor's ascending label order for equal scores. -/
def ahead [LinearOrder A] (q : A → ℝ) (a b : A) : Prop :=
  q b < q a ∨ q b = q a ∧ a ≤ b

private theorem ahead_trans [LinearOrder A] {q : A → ℝ} {a b c : A}
    (h : ahead q a b) (j : ahead q b c) : ahead q a c := by
  rcases h with h | ⟨h,hab⟩ <;> rcases j with j | ⟨j,hbc⟩
  · exact Or.inl (lt_trans j h)
  · exact Or.inl (j.trans_lt h)
  · exact Or.inl (j.trans_eq h)
  · exact Or.inr ⟨j.trans h, hab.trans hbc⟩

/-- The best omitted prior is an *attained* envelope. Testing that one label
and the touched labels suffices even for deterministic lexicographic ties.
Apply this once to tuples and separately to lemmas after sparse marginalization. -/
theorem omitted_prior_winner_certificate [LinearOrder A] (touched : Set A)
    (p q : A → ℝ) (base : ℝ) (hb : 0 < base)
    (off : ∀ a ∉ touched, q a = base * p a) (m w : A) (hm : m ∉ touched)
    (top : ∀ a ∉ touched, ahead p m a) :
    (∀ a, ahead q w a) ↔ (∀ a ∈ touched, ahead q w a) ∧ ahead q w m := by
  constructor
  · intro all; exact ⟨fun a _ => all a, all m⟩
  · rintro ⟨tested, best⟩ a
    by_cases ha : a ∈ touched
    · exact tested a ha
    · apply ahead_trans best
      simpa [ahead, off a ha, off m hm, hb.ne', mul_lt_mul_left hb] using top a ha

/-- Rounding-safe specialization. At any unposted label each level executes the
same unary operation on the preceding floating value. Equal initial values
therefore remain exactly equal with arbitrary deterministic rounding. -/
theorem rounded_unposted_class {A B : Type} (ss : List (A → B → B)) (a b : A)
    (same : ∀ step ∈ ss, ∀ v, step a v = step b v) (v : B) :
    ss.foldl (fun x step => step a x) v = ss.foldl (fun x step => step b x) v := by
  induction ss generalizing v with
  | nil => rfl
  | cons s ss ih =>
    simp only [List.foldl_cons, same s (by simp)]
    exact ih (fun t ht => same t (by simp [ht])) _

end IlmTheory.OpenSpelling
