import Mathlib

/-!
# A field of meaning images: superposition, decay, stability

The `field` option of the view mixer (`ilm/mixer.py`) keeps, at each of a few time scales, a vector that every
sign read adds its own vector to, after the vector already there has decayed by a factor `l`:
`h (t + 1) = l • h t + u t`. This is a leaky integrator, the simplest damped linear dynamical system, and a
bank of them at several decays is a memory of the passage at several time scales.

Proved here, for vectors in any real normed space:

* the field is the superposition of the signs' vectors, each weighted by the decay raised to its age
  (`field_closed_form`): the meaning of a context as the superposition of the images of its signs, with
  recency as the weight;
* the field of a sum of assignments is the sum of their fields (`field_add`), and scales with them
  (`field_smul`): the superposition principle of linear physics;
* with `0 ≤ l < 1` and every vector of length at most one, the field never exceeds `1 / (1 - l)` in length,
  whatever the text (`field_bounded`): the damped system is stable, so the linear units that read it work on
  bounded inputs and the regret bound of `IlmTheory.Mixer.unit_within_best_fixed_weights` applies to them.
-/

namespace IlmTheory.Field

open Finset

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The field after `t` signs, the vectors of the signs being `u 0, u 1, …`. -/
def field (l : ℝ) (u : ℕ → E) : ℕ → E
  | 0 => 0
  | t + 1 => l • field l u t + u t

theorem field_closed_form (l : ℝ) (u : ℕ → E) (t : ℕ) :
    field l u t = ∑ k in range t, l ^ (t - 1 - k) • u k := by
  induction t with
  | zero => simp [field]
  | succ t ih =>
    rw [field, ih, smul_sum, sum_range_succ]
    congr 1
    · apply sum_congr rfl
      intro k hk
      have hk' : k < t := mem_range.mp hk
      rw [smul_smul, ← pow_succ']
      congr 2
      omega
    · simp

theorem field_add (l : ℝ) (u w : ℕ → E) (t : ℕ) : field l (u + w) t = field l u t + field l w t := by
  induction t with
  | zero => simp [field]
  | succ t ih =>
    simp only [field, ih, Pi.add_apply, smul_add]
    abel

theorem field_smul (l c : ℝ) (u : ℕ → E) (t : ℕ) : field l (c • u) t = c • field l u t := by
  induction t with
  | zero => simp [field]
  | succ t ih =>
    simp only [field, ih, Pi.smul_apply, smul_add, smul_smul, mul_comm l c]

theorem field_bounded {l : ℝ} (hl0 : 0 ≤ l) (hl1 : l < 1) (u : ℕ → E) (hu : ∀ k, ‖u k‖ ≤ 1) (t : ℕ) :
    ‖field l u t‖ ≤ 1 / (1 - l) := by
  have h1 : 0 < 1 - l := by linarith
  induction t with
  | zero => simp only [field, norm_zero]; exact div_nonneg zero_le_one h1.le
  | succ t ih =>
    calc ‖field l u (t + 1)‖ = ‖l • field l u t + u t‖ := rfl
      _ ≤ ‖l • field l u t‖ + ‖u t‖ := norm_add_le _ _
      _ = l * ‖field l u t‖ + ‖u t‖ := by rw [norm_smul, Real.norm_of_nonneg hl0]
      _ ≤ l * (1 / (1 - l)) + 1 := by gcongr; exact hu t
      _ = 1 / (1 - l) := by field_simp

/-- The share a sign `x` has in the field after `t` signs `s 0, s 1, …`: the decay raised to the age of each place
where it stood. -/
def share (l : ℝ) {σ : Type*} [DecidableEq σ] (s : ℕ → σ) (x : σ) (t : ℕ) : ℝ :=
  ∑ k in range t, if s k = x then l ^ (t - 1 - k) else 0

/-- Changing the vector of one sign by `δ` moves the field by exactly that sign's share times `δ`. So the gradient of
anything read from the field with respect to that sign's vector is its share times the gradient with respect to the
field: the step the `field_learn` option of `ilm/mixer.py` gives the vectors of the last signs, each weighted by
the decay raised to its age (the library keeps only the last K places of each share). -/
theorem field_moves_with_one_vector {σ : Type*} [DecidableEq σ] (l : ℝ) (s : ℕ → σ) (v : σ → E) (x : σ) (δ : E)
    (t : ℕ) :
    field l (fun k => v (s k) + if s k = x then δ else 0) t = field l (fun k => v (s k)) t + share l s x t • δ := by
  have h : (fun k => v (s k) + if s k = x then δ else 0) = (fun k => v (s k)) + (fun k => if s k = x then δ else 0) :=
    rfl
  rw [h, field_add, field_closed_form l (fun k => if s k = x then δ else 0), share, sum_smul]
  congr 1
  apply sum_congr rfl
  intro k _
  split_ifs <;> simp

/-- A sign that has not stood in the text has no share, and changing its vector does not move the field. -/
theorem share_of_absent {σ : Type*} [DecidableEq σ] (l : ℝ) (s : ℕ → σ) (x : σ) (t : ℕ) (hx : ∀ k < t, s k ≠ x) :
    share l s x t = 0 := by
  unfold share
  apply sum_eq_zero
  intro k hk
  simp [hx k (mem_range.mp hk)]

/-- The readouts see each time scale's block of the field normalised to length one. A step `g` asked of the normalised
block `x` is passed back to the field as `g - ⟨x, g⟩ x` (divided by the block's length): the part of `g` that would only
lengthen `x` is removed. What is passed back is orthogonal to `x`, so to first order the step turns the block and does
not stretch it. -/
theorem projected_step_orthogonal {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] (x g : F) (hx : ‖x‖ = 1) :
    (inner x (g - (inner x g : ℝ) • x) : ℝ) = 0 := by
  rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hx]
  ring

/-- Signs built from parts. If each sign's vector is the sum of the vectors of its parts (a character's components, a
word's letters), the field of the signs is the superposition of the parts' vectors, each weighted by its own share: the
decay raised to the age of every place where a sign containing it stood. A part met in many signs is one image, seen
through all of them. -/
theorem field_of_parts {σ π : Type*} [Fintype π] [DecidableEq π] (l : ℝ) (s : ℕ → σ) (P : σ → Finset π) (w : π → E)
    (t : ℕ) :
    field l (fun k => ∑ p in P (s k), w p) t
      = ∑ p : π, (∑ k in range t, if p ∈ P (s k) then l ^ (t - 1 - k) else 0) • w p := by
  rw [field_closed_form]
  have h : ∀ k, l ^ (t - 1 - k) • ∑ p in P (s k), w p
      = ∑ p : π, (if p ∈ P (s k) then l ^ (t - 1 - k) else 0) • w p := by
    intro k
    rw [Finset.smul_sum]
    have e : ∀ p, (if p ∈ P (s k) then l ^ (t - 1 - k) else 0) • w p
        = if p ∈ P (s k) then l ^ (t - 1 - k) • w p else 0 := by
      intro p
      split_ifs <;> simp
    simp_rw [e]
    rw [Finset.sum_ite_mem, Finset.univ_inter]
  simp_rw [h, Finset.sum_smul]
  exact Finset.sum_comm

/-- The field is the superposition of the signs' vectors, each weighted by its share: what has been read enters only
through how much of each sign is still present. -/
theorem field_is_shares {σ : Type*} [Fintype σ] [DecidableEq σ] (l : ℝ) (s : ℕ → σ) (v : σ → E) (t : ℕ) :
    field l (fun k => v (s k)) t = ∑ x : σ, share l s x t • v x := by
  have h := field_of_parts l s (fun x => ({x} : Finset σ)) v t
  simp only [Finset.sum_singleton, Finset.mem_singleton] at h
  rw [h]
  apply Finset.sum_congr rfl
  intro x _
  congr 1
  unfold share
  apply Finset.sum_congr rfl
  intro k _
  by_cases hx : s k = x
  · simp [hx]
  · have hx' : ¬ x = s k := fun e => hx e.symm
    simp [hx, hx']

/-- A linear readout `w` of the field is a model of the decayed bag of signs read so far whose weight for each sign is
`⟨w, v x⟩`: one weight a sign, but tied through the signs' vectors, a factorisation of rank at most the dimension of the
vectors. What a readout learns about one sign it has learned, in proportion, about every sign whose vector lies near it:
the mathematical form of the field's generalisation. -/
theorem readout_is_tied_bag {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] {σ : Type*} [Fintype σ]
    [DecidableEq σ] (l : ℝ) (s : ℕ → σ) (v : σ → F) (w : F) (t : ℕ) :
    (inner w (field l (fun k => v (s k)) t) : ℝ) = ∑ x : σ, share l s x t * (inner w (v x) : ℝ) := by
  rw [field_is_shares, inner_sum]
  apply Finset.sum_congr rfl
  intro x _
  rw [real_inner_smul_right]

/-- Fields at several time scales, combined with weights `c`, are one superposition whose weight for the sign read
`a + 1` places back is `∑ₖ cₖ λₖ ^ a`: the scales mix into a single weighting by age. -/
theorem scales_combine {K : ℕ} (lam : Fin K → ℝ) (c : Fin K → ℝ) (u : ℕ → E) (t : ℕ) :
    ∑ k, c k • field (lam k) u t = ∑ j in range t, (∑ k, c k * lam k ^ (t - 1 - j)) • u j := by
  simp_rw [field_closed_form, Finset.smul_sum, smul_smul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [← Finset.sum_smul]

/-- With `K` distinct decays, weights on the scales can be chosen to give the last `K` signs any weights at all (a
Vandermonde system): a linear readout of a field at `K` time scales can single out each of the last `K` signs, so the
field carries their order as well as the gist of the passage. -/
theorem scales_place_any_weights {K : ℕ} (lam : Fin K → ℝ) (hl : Function.Injective lam) (β : Fin K → ℝ) :
    ∃ c : Fin K → ℝ, ∀ a : Fin K, ∑ k, c k * lam k ^ (a : ℕ) = β a := by
  have hdet : IsUnit (Matrix.vandermonde lam).det := by
    rw [isUnit_iff_ne_zero]
    exact Matrix.det_vandermonde_ne_zero_iff.mpr hl
  refine ⟨Matrix.vecMul β (Matrix.vandermonde lam)⁻¹, fun a => ?_⟩
  have h : Matrix.vecMul (Matrix.vecMul β (Matrix.vandermonde lam)⁻¹) (Matrix.vandermonde lam) = β := by
    rw [Matrix.vecMul_vecMul, Matrix.nonsing_inv_mul _ hdet, Matrix.vecMul_one]
  have := congrFun h a
  simpa [Matrix.vecMul, Matrix.dotProduct, Matrix.vandermonde_apply] using this

section Linear

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- A linear recurrent memory: a state in `ℝⁿ` updated by a fixed matrix, `h (t + 1) = A h t + u t`. -/
def linrec (A : Matrix n n ℝ) (u : ℕ → n → ℝ) : ℕ → n → ℝ
  | 0 => 0
  | t + 1 => A *ᵥ linrec A u t + u t

/-- Every linear recurrent memory whose matrix is diagonalisable over the reals, `A = P D P⁻¹`, is a bank of fields:
in the coordinates of `P` its state is, coordinate by coordinate, a leaky integrator with decay `d i` fed by the
`i`-th coordinate of `P⁻¹ u`. The field is the canonical form of such memories; a diagonal state-space model is a field
of meaning images in other coordinates. -/
theorem linrec_is_bank_of_fields (A P : Matrix n n ℝ) (d : n → ℝ) (hP : IsUnit P.det)
    (hA : A = P * diagonal d * P⁻¹) (u : ℕ → n → ℝ) (t : ℕ) :
    linrec A u t = P *ᵥ (fun i => field (d i) (fun k => (P⁻¹ *ᵥ u k) i) t) := by
  induction t with
  | zero =>
    have h0 : (fun i => field (d i) (fun k => (P⁻¹ *ᵥ u k) i) 0) = (0 : n → ℝ) := by
      funext
      simp [field]
    rw [h0, mulVec_zero]
    rfl
  | succ t ih =>
    rw [linrec, ih, hA]
    have h1 : (P * diagonal d * P⁻¹) *ᵥ (P *ᵥ (fun i => field (d i) (fun k => (P⁻¹ *ᵥ u k) i) t))
        = P *ᵥ (diagonal d *ᵥ (fun i => field (d i) (fun k => (P⁻¹ *ᵥ u k) i) t)) := by
      rw [mulVec_mulVec, Matrix.mul_assoc, nonsing_inv_mul _ hP, Matrix.mul_one, ← mulVec_mulVec]
    have h2 : u t = P *ᵥ (P⁻¹ *ᵥ u t) := by
      rw [mulVec_mulVec, mul_nonsing_inv _ hP, one_mulVec]
    have h3 : (diagonal d *ᵥ (fun i => field (d i) (fun k => (P⁻¹ *ᵥ u k) i) t)) + P⁻¹ *ᵥ u t
        = (fun i => field (d i) (fun k => (P⁻¹ *ᵥ u k) i) (t + 1)) := by
      funext i
      simp only [Pi.add_apply, mulVec_diagonal, field, smul_eq_mul]
    rw [h1]
    conv_lhs => rw [h2]
    rw [← mulVec_add, h3]

end Linear

section ScaleVectors

/-- With one number for a sign, how its weight divides among the time scales is the same for every sign: whatever the
readout's weights `w₁`, `w₂` at two scales, two signs' weights there stand in one proportion. -/
theorem shared_vector_same_division {σ : Type*} (w₁ w₂ : ℝ) (v : σ → ℝ) (c c' : σ) :
    (w₁ * v c) * (w₂ * v c') = (w₂ * v c) * (w₁ * v c') := by ring

/-- With a number for each sign at each scale (`field_scale_vectors` in `ilm/mixer.py`) two signs can divide
themselves differently, one wholly in the fast scale and the other wholly in the slow one, which no readout of one
number a sign reproduces. -/
theorem scale_vectors_divide_freely :
    ∃ v₁ v₂ : Bool → ℝ, ¬ ∃ (w₁ w₂ : ℝ) (v : Bool → ℝ), ∀ c, v₁ c = w₁ * v c ∧ v₂ c = w₂ * v c := by
  refine ⟨fun c => cond c 1 0, fun c => cond c 0 1, ?_⟩
  rintro ⟨w₁, w₂, v, h⟩
  have a : (1 : ℝ) = w₁ * v true ∧ (0 : ℝ) = w₂ * v true := h true
  have b : (0 : ℝ) = w₁ * v false ∧ (1 : ℝ) = w₂ * v false := h false
  rcases mul_eq_zero.mp a.2.symm with h0 | h0
  · have h1 := b.2
    rw [h0, zero_mul] at h1
    exact one_ne_zero h1
  · have h1 := a.1
    rw [h0, mul_zero] at h1
    exact one_ne_zero h1

end ScaleVectors

end IlmTheory.Field
