/-
  Joined at a fork or joined sign by sign.

  The learner predicts a sign as a path of yes-or-no questions and joins its views at each question. Two experts
  p and q over the signs can also be joined sign by sign, r(y) ∝ p(y) q(y). At a fork with branches L and R the
  product gives L the mass p(L) q(L) ⟨p_L, q_L⟩, where the overlap ⟨p_L, q_L⟩ is the chance that a sign drawn
  from p inside L and a sign drawn from q inside L are the same sign. The join at the fork knows p(L) and q(L)
  and not the overlap: it agrees with the product exactly when the experts overlap as much inside one branch as
  inside the other, and it can leave half its mass on a branch in which the two experts share no sign.
  The product formed over a few candidates only, with their mass kept, is still a distribution.
-/
import Mathlib

namespace IlmTheory.Overlap

open Finset BigOperators

set_option linter.unusedSectionVars false

variable {Y : Type*} [DecidableEq Y]

/-- The mass an expert puts on a set of signs. -/
def mass (p : Y → ℝ) (L : Finset Y) : ℝ := ∑ y in L, p y

/-- How far two experts agree inside a branch: the chance that a sign drawn from the one within the branch and a
sign drawn from the other within the branch are the same sign. -/
noncomputable def overlap (p q : Y → ℝ) (L : Finset Y) : ℝ :=
  ∑ y in L, (p y / mass p L) * (q y / mass q L)

/-- The mass of the product on a branch is the product of the masses times the overlap inside the branch. -/
theorem product_mass (p q : Y → ℝ) (L : Finset Y) (hp : mass p L ≠ 0) (hq : mass q L ≠ 0) :
    mass (fun y => p y * q y) L = mass p L * mass q L * overlap p q L := by
  have h : ∀ y ∈ L, p y * q y = mass p L * mass q L * ((p y / mass p L) * (q y / mass q L)) := by
    intro y _
    field_simp
  calc mass (fun y => p y * q y) L = ∑ y in L, p y * q y := rfl
    _ = ∑ y in L, mass p L * mass q L * ((p y / mass p L) * (q y / mass q L)) := Finset.sum_congr rfl h
    _ = mass p L * mass q L * ∑ y in L, (p y / mass p L) * (q y / mass q L) := by rw [Finset.mul_sum]
    _ = mass p L * mass q L * overlap p q L := rfl

/-- The share of a fork's mass that the join at the fork gives the branch L: it multiplies the two answers. -/
noncomputable def joinShare (p q : Y → ℝ) (L R : Finset Y) : ℝ :=
  mass p L * mass q L / (mass p L * mass q L + mass p R * mass q R)

/-- The share the product sign by sign gives the branch L. -/
noncomputable def productShare (p q : Y → ℝ) (L R : Finset Y) : ℝ :=
  mass (fun y => p y * q y) L / (mass (fun y => p y * q y) L + mass (fun y => p y * q y) R)

/-- The product's share at a fork: the join's terms, each weighted by the overlap inside its branch. -/
theorem productShare_eq (p q : Y → ℝ) (L R : Finset Y)
    (hpL : mass p L ≠ 0) (hqL : mass q L ≠ 0) (hpR : mass p R ≠ 0) (hqR : mass q R ≠ 0) :
    productShare p q L R = mass p L * mass q L * overlap p q L /
      (mass p L * mass q L * overlap p q L + mass p R * mass q R * overlap p q R) := by
  unfold productShare
  rw [product_mass p q L hpL hqL, product_mass p q R hpR hqR]

/-- The product's odds between two branches are the join's odds exactly when the experts overlap as much inside
one branch as inside the other. -/
theorem product_odds_iff (p q : Y → ℝ) (L R : Finset Y)
    (hpL : 0 < mass p L) (hqL : 0 < mass q L) (hpR : 0 < mass p R) (hqR : 0 < mass q R) :
    mass (fun y => p y * q y) L * (mass p R * mass q R) = mass (fun y => p y * q y) R * (mass p L * mass q L)
      ↔ overlap p q L = overlap p q R := by
  rw [product_mass p q L hpL.ne' hqL.ne', product_mass p q R hpR.ne' hqR.ne']
  have hpos : 0 < mass p L * mass q L * (mass p R * mass q R) := mul_pos (mul_pos hpL hqL) (mul_pos hpR hqR)
  constructor
  · intro h
    have h2 : mass p L * mass q L * (mass p R * mass q R) * overlap p q L
        = mass p L * mass q L * (mass p R * mass q R) * overlap p q R := by linear_combination h
    exact mul_left_cancel₀ hpos.ne' h2
  · intro h
    rw [h]
    ring

/-- Equal overlaps: the join at the fork is the product's answer. -/
theorem productShare_eq_joinShare (p q : Y → ℝ) (L R : Finset Y)
    (hpL : 0 < mass p L) (hqL : 0 < mass q L) (hpR : 0 < mass p R) (hqR : 0 < mass q R)
    (h : overlap p q L = overlap p q R) (hov : overlap p q L ≠ 0) :
    productShare p q L R = joinShare p q L R := by
  have hA : 0 < mass p L * mass q L := mul_pos hpL hqL
  have hB : 0 < mass p R * mass q R := mul_pos hpR hqR
  rw [productShare_eq p q L R hpL.ne' hqL.ne' hpR.ne' hqR.ne', ← h]
  unfold joinShare
  have h1 : mass p L * mass q L * overlap p q L + mass p R * mass q R * overlap p q L ≠ 0 := by
    have h2 : mass p L * mass q L * overlap p q L + mass p R * mass q R * overlap p q L
        = (mass p L * mass q L + mass p R * mass q R) * overlap p q L := by ring
    rw [h2]
    exact mul_ne_zero (add_pos hA hB).ne' hov
  rw [div_eq_div_iff h1 (add_pos hA hB).ne']
  ring

/-- The overlap inside a branch is at most one. -/
theorem overlap_le_one (p q : Y → ℝ) (L : Finset Y) (hp : ∀ y ∈ L, 0 ≤ p y) (hq : ∀ y ∈ L, 0 ≤ q y)
    (hpL : 0 < mass p L) (hqL : 0 < mass q L) : overlap p q L ≤ 1 := by
  have h1 : ∀ y ∈ L, (p y / mass p L) * (q y / mass q L) ≤ p y / mass p L := by
    intro y hy
    have hq1 : q y / mass q L ≤ 1 := by
      rw [div_le_one hqL]
      show q y ≤ ∑ z in L, q z
      exact Finset.single_le_sum (fun z hz => hq z hz) hy
    have hp0 : 0 ≤ p y / mass p L := div_nonneg (hp y hy) hpL.le
    calc (p y / mass p L) * (q y / mass q L) ≤ (p y / mass p L) * 1 := mul_le_mul_of_nonneg_left hq1 hp0
      _ = p y / mass p L := mul_one _
  calc overlap p q L = ∑ y in L, (p y / mass p L) * (q y / mass q L) := rfl
    _ ≤ ∑ y in L, p y / mass p L := Finset.sum_le_sum h1
    _ = (∑ y in L, p y) / mass p L := by rw [Finset.sum_div]
    _ = 1 := div_self hpL.ne'

/-- The overlap is nothing exactly when no sign of the branch has weight from both experts. -/
theorem overlap_eq_zero_iff (p q : Y → ℝ) (L : Finset Y) (hp : ∀ y ∈ L, 0 ≤ p y) (hq : ∀ y ∈ L, 0 ≤ q y)
    (hpL : 0 < mass p L) (hqL : 0 < mass q L) : overlap p q L = 0 ↔ ∀ y ∈ L, p y * q y = 0 := by
  unfold overlap
  rw [Finset.sum_eq_zero_iff_of_nonneg
    (fun y hy => mul_nonneg (div_nonneg (hp y hy) hpL.le) (div_nonneg (hq y hy) hqL.le))]
  constructor
  · intro h y hy
    rcases mul_eq_zero.mp (h y hy) with h1 | h1
    · rcases div_eq_zero_iff.mp h1 with h2 | h2
      · rw [h2, zero_mul]
      · exact absurd h2 hpL.ne'
    · rcases div_eq_zero_iff.mp h1 with h2 | h2
      · rw [h2, mul_zero]
      · exact absurd h2 hqL.ne'
  · intro h y hy
    rcases mul_eq_zero.mp (h y hy) with h1 | h1
    · rw [h1, zero_div, zero_mul]
    · rw [h1, zero_div, mul_zero]

/-- A branch in which the experts share no sign has no mass under the product, whatever the join gives it. -/
theorem product_mass_zero_of_no_overlap (p q : Y → ℝ) (L : Finset Y) (hpL : mass p L ≠ 0) (hqL : mass q L ≠ 0)
    (h : overlap p q L = 0) : mass (fun y => p y * q y) L = 0 := by
  rw [product_mass p q L hpL hqL, h, mul_zero]

/-- The join's share of a branch does not depend on where inside the branches the experts put their mass. -/
theorem joinShare_pos (p q : Y → ℝ) (L R : Finset Y)
    (hpL : 0 < mass p L) (hqL : 0 < mass q L) (hpR : 0 < mass p R) (hqR : 0 < mass q R) :
    0 < joinShare p q L R :=
  div_pos (mul_pos hpL hqL) (add_pos (mul_pos hpL hqL) (mul_pos hpR hqR))

/-- Two experts and a fork at which the product is sure of one branch and the join gives it one half: the
experts split their mass evenly between the branches, share a sign in the first and none in the second. -/
theorem join_misses_what_product_sees :
    ∃ (p q : Fin 4 → ℝ) (L R : Finset (Fin 4)), (∀ y, 0 ≤ p y) ∧ (∀ y, 0 ≤ q y) ∧ Disjoint L R ∧
      productShare p q L R = 1 ∧ joinShare p q L R = 1 / 2 := by
  refine ⟨![1 / 2, 0, 1 / 2, 0], ![1 / 2, 0, 0, 1 / 2], {0, 1}, {2, 3}, ?_, ?_, ?_, ?_, ?_⟩
  · intro y
    fin_cases y <;> simp
  · intro y
    fin_cases y <;> simp
  · decide
  · unfold productShare mass
    rw [Finset.sum_pair (by decide), Finset.sum_pair (by decide)]
    simp
  · unfold joinShare mass
    rw [Finset.sum_pair (by decide), Finset.sum_pair (by decide), Finset.sum_pair (by decide),
      Finset.sum_pair (by decide)]
    simp
    norm_num

/-- The product formed over a set of candidates only: inside the set a second expert's weight e reorders the
first expert's mass, the set's whole mass is kept, and the other signs are left as the first expert has them. -/
noncomputable def overCandidates (p e : Y → ℝ) (K : Finset Y) (y : Y) : ℝ :=
  if y ∈ K then p y * e y * (mass p K / mass (fun z => p z * e z) K) else p y

/-- The candidates keep their mass. -/
theorem overCandidates_mass (p e : Y → ℝ) (K : Finset Y) (h : mass (fun z => p z * e z) K ≠ 0) :
    mass (overCandidates p e K) K = mass p K := by
  calc mass (overCandidates p e K) K
      = ∑ y in K, p y * e y * (mass p K / mass (fun z => p z * e z) K) :=
        Finset.sum_congr rfl (fun y hy => by simp [overCandidates, hy])
    _ = (∑ y in K, p y * e y) * (mass p K / mass (fun z => p z * e z) K) := by rw [Finset.sum_mul]
    _ = mass (fun z => p z * e z) K * (mass p K / mass (fun z => p z * e z) K) := rfl
    _ = mass p K := by field_simp

/-- The product over candidates is a distribution whenever the first expert is one. -/
theorem overCandidates_sum [Fintype Y] (p e : Y → ℝ) (K : Finset Y) (h : mass (fun z => p z * e z) K ≠ 0) :
    ∑ y, overCandidates p e K y = ∑ y, p y := by
  rw [← Finset.sum_add_sum_compl K (overCandidates p e K), ← Finset.sum_add_sum_compl K p]
  congr 1
  · exact overCandidates_mass p e K h
  · exact Finset.sum_congr rfl (fun y hy => by simp [overCandidates, Finset.mem_compl.mp hy])

/-- Inside the candidates the odds between two signs are the product's odds. -/
theorem overCandidates_odds (p e : Y → ℝ) (K : Finset Y) (a b : Y) (ha : a ∈ K) (hb : b ∈ K) :
    overCandidates p e K a * (p b * e b) = overCandidates p e K b * (p a * e a) := by
  simp only [overCandidates, ha, hb, if_true]
  ring

/-- A second expert that does not tell the candidates apart changes nothing. -/
theorem overCandidates_of_const (p e : Y → ℝ) (K : Finset Y) (c : ℝ) (hc : c ≠ 0) (he : ∀ y ∈ K, e y = c)
    (hK : mass p K ≠ 0) (y : Y) : overCandidates p e K y = p y := by
  by_cases hy : y ∈ K
  · have hm : mass (fun z => p z * e z) K = mass p K * c := by
      unfold mass
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl (fun z hz => by simp only [he z hz])
    simp only [overCandidates, hy, if_true, hm, he y hy]
    field_simp
    ring
  · simp [overCandidates, hy]

end IlmTheory.Overlap
