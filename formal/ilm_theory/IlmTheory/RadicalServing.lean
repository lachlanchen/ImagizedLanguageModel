import IlmTheory.RadicalSurface

/-! Pruning whole texts in the radical-conditioned Shuowen opening writer. -/

namespace IlmTheory.RadicalServing

open IlmTheory.Routes (endpointMass)
open scoped BigOperators

variable {R T G : Type*}

/-- For a novel spelling with exactly one variable binding the literal prior
and observed count are absent. Its complete mass factors into a radical
factor and the integer global count of the binding template. -/
theorem novel_singleton_mass [Fintype R] [Fintype T] [DecidableEq G]
    (q : R → ℝ) (count : R → T → ℕ) (total : R → ℕ) (freq : T → ℕ) (N : ℕ)
    (render : R → T → G) (observed : G → Prop) (hasSlot : T → Prop)
    (literal_seen : ∀ i j, ¬hasSlot j → observed (render i j))
    (count_seen : ∀ i j, 0 < count i j → observed (render i j))
    (g : G) (r : R) (t : T) (novel : ¬observed g)
    (single : ∀ i j, (hasSlot j ∧ render i j = g) ↔ (i = r ∧ j = t)) :
    (∑ i, q i * endpointMass
      (fun j => ((count i j : ℝ) + 8 * ((freq j : ℝ) / N)) / (total i + 8))
      (render i) g) = (8 * q r / (total r + 8) / N) * freq t := by
  classical
  have hit (i : R) (j : T) : render i j = g ↔ i = r ∧ j = t := by
    refine ⟨fun h => (single i j).mp ⟨?_, h⟩, fun h => ((single i j).mpr h).2⟩
    exact of_not_not fun hn => novel (h ▸ literal_seen i j hn)
  have hrt := (hit r t).mpr ⟨rfl, rfl⟩
  have zero : count r t = 0 := by
    by_contra hn
    exact novel (hrt ▸ count_seen r t (Nat.pos_of_ne_zero hn))
  have inner (i : R) :
      endpointMass (fun j => ((count i j : ℝ) + 8 * ((freq j : ℝ) / N)) / (total i + 8))
        (render i) g = if i = r then 8 * ((freq t : ℝ) / N) / (total r + 8) else 0 := by
    by_cases h : i = r
    · subst i
      simp [endpointMass, hit, zero]
    · simp [endpointMass, hit, h]
  simp_rw [inner]
  simp [mul_ite, div_eq_mul_inv]
  ring

/-- All observed and collision texts are outside `single` and are kept.
Every highest-frequency singleton of each radical is also kept. -/
def retained (single : G → Prop) (rad : G → R) (freq : G → ℕ) (g : G) : Prop :=
  single g → ∀ k, single k → rad k = rad g → freq k ≤ freq g

private theorem omitted_has_higher [Fintype G] (single : G → Prop) (rad : G → R)
    (freq : G → ℕ) (g : G) (drop : ¬retained single rad freq g) :
    single g ∧ ∃ k, retained single rad freq k ∧ single k ∧ rad k = rad g ∧ freq g < freq k := by
  classical
  have sg : single g := of_not_not fun h => drop (fun sg => (h sg).elim)
  let group := Finset.univ.filter (fun k => single k ∧ rad k = rad g)
  have mem (k : G) : k ∈ group ↔ single k ∧ rad k = rad g := by simp [group]
  obtain ⟨k, hk, top⟩ := Finset.exists_max_image group freq ⟨g, (mem g).mpr ⟨sg, rfl⟩⟩
  obtain ⟨sk, same⟩ := (mem k).mp hk
  have keep : retained single rad freq k :=
    fun _ j sj eq => top j ((mem j).mpr ⟨sj, eq.trans same⟩)
  have strict : freq g < freq k := by
    by_contra! le
    exact drop fun _ j sj eq => (top j ((mem j).mpr ⟨sj, eq⟩)).trans le
  exact ⟨sg, k, keep, sk, same, strict⟩

private theorem all_modes_of_dominance (keep : G → Prop) (score : G → ℝ)
    (posMass : ∀ g, 0 ≤ score g) (positive : ∃ g, 0 < score g)
    (beats : ∀ g, ¬keep g → score g = 0 ∨ ∃ k, keep k ∧ score g < score k)
    (winner : G) : (∀ g, score g ≤ score winner) ↔
      keep winner ∧ (∀ g, keep g → score g ≤ score winner) := by
  constructor
  · intro best
    refine ⟨?_, fun g _ => best g⟩
    by_contra drop
    rcases beats winner drop with hz | ⟨k, _, hk⟩
    · obtain ⟨k, hk⟩ := positive
      exact (not_lt_of_ge (best k)) (hz ▸ hk)
    · exact (not_lt_of_ge (best k)) hk
  · rintro ⟨_, best⟩ g
    by_cases mem : keep g
    · exact best g mem
    · rcases beats g mem with hz | ⟨k, hk, better⟩
      · exact hz ▸ posMass winner
      · exact better.le.trans (best k hk)

/-- Every global maximizer is retained and every retained maximizer is global.
A singleton radical with zero factor has zero mass. Unit total makes the global
maximum positive even in this case. The scores of collision texts are unrestricted
apart from the probability-law hypotheses. -/
theorem all_modes_retained [Fintype G] (single : G → Prop) (rad : G → R)
    (freq : G → ℕ) (weight : R → ℝ) (score : G → ℝ)
    (nonneg : ∀ r, 0 ≤ weight r) (posMass : ∀ g, 0 ≤ score g)
    (total : ∑ g, score g = 1)
    (factor : ∀ g, single g → score g = weight (rad g) * freq g) (winner : G) :
    (∀ g, score g ≤ score winner) ↔
      retained single rad freq winner ∧ (∀ g, retained single rad freq g → score g ≤ score winner) := by
  classical
  have positive : ∃ g, 0 < score g := by
    by_contra! h
    have := Finset.sum_nonpos (s := Finset.univ) fun g _ => h g
    linarith
  have beats (g : G) (drop : ¬retained single rad freq g) :
      score g = 0 ∨ ∃ k, retained single rad freq k ∧ score g < score k := by
    obtain ⟨sg, k, keep, sk, same, lt⟩ := omitted_has_higher single rad freq g drop
    rcases (nonneg (rad g)).eq_or_lt with hz | hp
    · exact Or.inl (by rw [factor g sg, ← hz, zero_mul])
    · refine Or.inr ⟨k, keep, ?_⟩
      rw [factor g sg, factor k sk, same]
      exact mul_lt_mul_of_pos_left (by exact_mod_cast lt) hp
  exact all_modes_of_dominance _ _ posMass positive beats winner

/-- Operational binary64 guard. All omitted counts in a radical are at most
the runner-up. If its top mass rounds to zero, even the runner-up is zero.
Otherwise the retained top bucket must strictly beat the runner-up. Only
monotonicity in the integer count is required of the rounded kernel. -/
theorem rounded_bucket_guard (keep : G → Prop) (rad : G → R) (freq : G → ℕ)
    (runnerUp top : R → ℕ) (kernel : R → ℕ → ℝ) (score : G → ℝ)
    (posMass : ∀ g, 0 ≤ score g) (positive : ∃ g, 0 < score g)
    (mono : ∀ r, Monotone (kernel r))
    (outside : ∀ g, ¬keep g → score g = kernel (rad g) (freq g))
    (upper : ∀ g, ¬keep g → freq g ≤ runnerUp (rad g) ∧ runnerUp (rad g) ≤ top (rad g))
    (witness : ∀ g, ¬keep g → ∃ k, keep k ∧ score k = kernel (rad g) (top (rad g)))
    (guard : ∀ g, ¬keep g → kernel (rad g) (top (rad g)) = 0 ∨
      kernel (rad g) (runnerUp (rad g)) < kernel (rad g) (top (rad g))) (w : G) :
    (∀ g, score g ≤ score w) ↔ keep w ∧ (∀ g, keep g → score g ≤ score w) := by
  apply all_modes_of_dominance keep score posMass positive _ w
  intro g hg
  obtain ⟨below, levels⟩ := upper g hg
  have bound : score g ≤ kernel (rad g) (runnerUp (rad g)) := by
    rw [outside g hg]
    exact mono _ below
  rcases guard g hg with zero | strict
  · exact Or.inl (le_antisymm (zero ▸ bound.trans (mono _ levels)) (posMass g))
  · obtain ⟨k, hk, hscore⟩ := witness g hg
    exact Or.inr ⟨k, hk, hscore ▸ bound.trans_lt strict⟩

end IlmTheory.RadicalServing
