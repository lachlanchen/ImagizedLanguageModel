import Mathlib
import IlmTheory.Pairs

/-!
# Hidden units that read a field

`IlmTheory.Pairs` shows that a quadratic reading of a field of `d` numbers holds a term for every pair
of signs present. A quadratic reading costs `d * d` multiplications. This file gives its cheap form,
the one a learner can carry: hidden units, each a linear reading of the field passed through a square.

* **Squares of linear readings are a quadratic reading** (`squares_eq_quadratic`,
  `squares_read_pair_terms`): `H` units read the form `∑ k, v k • a k ⊗ a k`, at `H * d`
  multiplications, and give every pair of signs present the term `e x ⬝ᵥ M *ᵥ e y` of that form.
* **Every symmetric form is read by `d` such units** (`symmetric_is_squares`,
  `every_pair_table_of_a_field_by_squares`): by the spectral theorem. So what a field of `d` numbers
  can hold of pairs at all, `d` hidden units with a square read; a form that is a sum of `r` squares
  needs `r`.
* **One unit, one direction** (`one_unit_reads_agreement_along`): a single unit separates fields that
  agree along its reading from fields that cancel there, which no linear reading of the field does
  (`IlmTheory.Operators.sum_score_cannot_read_agreement` is the statement for sums of terms).
-/

namespace IlmTheory.Hidden

open Matrix IlmTheory.Pairs

section Squares

variable {n H : Type*} [Fintype n] [Fintype H]

/-- The form that hidden units with a square for their activation read: unit `k` reads the field with
`a k`, and its square is given the weight `v k`. -/
def formOf (v : H → ℝ) (a : H → n → ℝ) : Matrix n n ℝ := fun i j => ∑ k, v k * a k i * a k j

/-- **Squares of linear readings are a quadratic reading of the field.** -/
theorem squares_eq_quadratic (v : H → ℝ) (a : H → n → ℝ) (φ : n → ℝ) :
    ∑ k, v k * (a k ⬝ᵥ φ) ^ 2 = φ ⬝ᵥ (formOf v a *ᵥ φ) := by
  have h : ∀ k, v k * (a k ⬝ᵥ φ) ^ 2 = ∑ i, ∑ j, φ i * (v k * a k i * a k j) * φ j := by
    intro k
    rw [pow_two, dotProduct, Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [h]
  rw [Finset.sum_comm]
  simp only [dotProduct, mulVec, formOf]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

omit [Fintype n] in
/-- The form is symmetric. -/
theorem formOf_symm (v : H → ℝ) (a : H → n → ℝ) : (formOf v a).IsSymm := by
  ext i j
  simp only [formOf, transpose_apply]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- **Hidden squares read pair terms.** Over a field that is the sum of its signs' images, `H` units
give every pair of signs present the term of their form. -/
theorem squares_read_pair_terms {ι : Type*} (e : ι → n → ℝ) (v : H → ℝ) (a : H → n → ℝ)
    (h : Multiset ι) :
    ∑ k, v k * (a k ⬝ᵥ field e h) ^ 2 = pairSum (fun x y => e x ⬝ᵥ (formOf v a *ᵥ e y)) h := by
  rw [squares_eq_quadratic, quadratic_reading_of_field]

/-- **Every symmetric form is read by as many units as the field has numbers.** -/
theorem symmetric_is_squares [DecidableEq n] (M : Matrix n n ℝ) (hM : M.IsSymm) :
    ∃ (v : n → ℝ) (a : n → n → ℝ), ∀ φ : n → ℝ, φ ⬝ᵥ (M *ᵥ φ) = ∑ k, v k * (a k ⬝ᵥ φ) ^ 2 := by
  have hH : M.IsHermitian := (conjTranspose_eq_transpose_of_trivial M).trans hM
  refine ⟨hH.eigenvalues, fun k i => (hH.eigenvectorUnitary : Matrix n n ℝ) i k, fun φ => ?_⟩
  rw [squares_eq_quadratic]
  have hs : M = formOf hH.eigenvalues fun k i => (hH.eigenvectorUnitary : Matrix n n ℝ) i k := by
    ext i j
    conv_lhs => rw [hH.spectral_theorem]
    simp [formOf, Matrix.mul_apply, Matrix.diagonal_apply, Matrix.star_apply, mul_comm, mul_left_comm]
  rw [← hs]

/-- So whatever a field of `d` numbers holds of pairs of signs through a symmetric form, `d` hidden
units with a square give. -/
theorem every_pair_table_of_a_field_by_squares [DecidableEq n] {ι : Type*} (e : ι → n → ℝ)
    (M : Matrix n n ℝ) (hM : M.IsSymm) :
    ∃ (v : n → ℝ) (a : n → n → ℝ), ∀ h : Multiset ι,
      pairSum (fun x y => e x ⬝ᵥ (M *ᵥ e y)) h = ∑ k, v k * (a k ⬝ᵥ field e h) ^ 2 := by
  obtain ⟨v, a, hva⟩ := symmetric_is_squares M hM
  exact ⟨v, a, fun h => by rw [← quadratic_reading_of_field, hva]⟩

end Squares

section One

variable {n : Type*} [Fintype n]

/-- **One unit reads agreement along its direction.** Two images that the unit reads as `1` and `-1`:
the unit gives the fields of two that agree the value `4` and the field of two that differ `0`, while
every linear reading gives the mixed pair the mean of the two agreeing ones. -/
theorem one_unit_reads_agreement_along (a p q : n → ℝ) (hp : a ⬝ᵥ p = 1) (hq : a ⬝ᵥ q = -1) :
    (a ⬝ᵥ (p + p)) ^ 2 = 4 ∧ (a ⬝ᵥ (q + q)) ^ 2 = 4 ∧ (a ⬝ᵥ (p + q)) ^ 2 = 0 ∧
    ∀ w : n → ℝ, w ⬝ᵥ (p + q) = (w ⬝ᵥ (p + p) + w ⬝ᵥ (q + q)) / 2 := by
  refine ⟨?_, ?_, ?_, fun w => ?_⟩
  · rw [dotProduct_add, hp]; norm_num
  · rw [dotProduct_add, hq]; norm_num
  · rw [dotProduct_add, hp, hq]; norm_num
  · simp only [dotProduct_add]; ring

end One

end IlmTheory.Hidden
