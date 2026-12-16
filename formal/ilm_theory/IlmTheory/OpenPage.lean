import Mathlib.Data.Complex.Exponential
import Mathlib.LinearAlgebra.FiniteDimensional
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# What must survive a first look at a page?

At an ordinary detected position the optical law is a softmax of a
linear measurement. The camera before that measurement can be nonlinear.
Explicit gaps are point masses and require no logits. The decoder may be
arbitrary, including nonlinear. We ask for every posterior coordinate,
not just a fixed set of prompts or the winning mark.
-/

open Finset FiniteDimensional
open scoped Classical
noncomputable section
namespace IlmTheory.OpenPage

variable {A V W : Type} [Fintype A]
variable [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]

def mass (z : A → ℝ) (h : ℝ) : ℝ :=
  ∑ a, Real.exp (z a - h)

def answer (z : A → ℝ) (a : A) : ℝ :=
  Real.exp (z a) / ∑ i, Real.exp (z i)

theorem positive (z : A → ℝ) (a : A) : 0 < ∑ i, Real.exp (z i) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨a, mem_univ _⟩

/-- Recover one entry with just its own logit, the shift and the
denominator. This includes arbitrary future requests and repetitions. -/
theorem recover (z : A → ℝ) (h : ℝ) (a : A) :
    Real.exp (z a - h) / mass z h = answer z a := by
  have H : mass z h = (∑ i, Real.exp (z i)) / Real.exp h := by
    simp only [mass, Real.exp_sub, Finset.sum_div]
  rw [H, Real.exp_sub]
  exact div_div_div_cancel_right₀ (Real.exp_pos _).ne' _ _

theorem odds (z : A → ℝ) (i j : A) :
    answer z i / answer z j = Real.exp (z i - z j) := by
  rw [Real.exp_sub, answer, answer]
  exact div_div_div_cancel_right₀ (positive z i).ne' _ _

/-- The absolute origin of brightness scores is immaterial. -/
theorem answer_eq_iff (z y : A → ℝ) (a : A) :
    answer z = answer y ↔ (∀ i, z i - z a = y i - y a) := by
  constructor
  · intro h i
    apply Real.exp_injective
    rw [← odds, ← odds, h]
  · intro h
    funext i
    rw [← recover z (z a) i, ← recover y (y a) i]
    simp only [mass, h]

/-- An optical layer maps its hidden vector to the scores of all
supported glyphs. Subtraction of one coordinate removes exactly one
softmax symmetry, regardless of any further dependencies of the keys. -/
def contrast (L : V →ₗ[ℝ] (A → ℝ)) (a : A) : V →ₗ[ℝ] (A → ℝ) where
  toFun x i := L x i - L x a
  map_add' := by
    intro x y
    ext i
    simp only [map_add, Pi.add_apply]
    ring
  map_smul' := by
    intro c x
    ext i
    simp only [map_smul, Pi.smul_apply, RingHom.id_apply, smul_sub]

theorem indistinguishable (L : V →ₗ[ℝ] (A → ℝ)) (a : A) (x y : V) :
    answer (L x) = answer (L y) ↔ x - y ∈ LinearMap.ker (contrast L a) := by
  rw [answer_eq_iff _ _ a, LinearMap.mem_ker, map_sub, sub_eq_zero]
  exact funext_iff.symm

def Sufficient (L : V →ₗ[ℝ] (A → ℝ)) (store : V →ₗ[ℝ] W) : Prop :=
  ∃ decode : W → A → ℝ, ∀ x, decode (store x) = answer (L x)

/-- Exact criterion for a compressed state even if its decoder is allowed
to be an arbitrary function. For sufficiency choose a representative only
for states in the image. -/
theorem sufficient_iff (L : V →ₗ[ℝ] (A → ℝ)) (a : A) (store : V →ₗ[ℝ] W) :
    Sufficient L store ↔ LinearMap.ker store ≤ LinearMap.ker (contrast L a) := by
  constructor
  · rintro ⟨read, ok⟩ x hx
    have eq : answer (L x) = answer (L 0) := by
      rw [← ok, ← ok, LinearMap.mem_ker.mp hx, map_zero]
    simpa only [sub_zero] using (indistinguishable L a x 0).mp eq
  · intro sub
    let read : W → A → ℝ := fun w =>
      if h : ∃ x, store x = w then answer (L h.choose) else 0
    refine ⟨read, ?_⟩
    intro x
    have h : ∃ y, store y = store x := ⟨x, rfl⟩
    dsimp only [read]
    rw [dif_pos h, indistinguishable L a]
    apply sub
    rw [LinearMap.mem_ker, map_sub, sub_eq_zero]
    exact h.choose_spec

theorem contrast_sufficient (L : V →ₗ[ℝ] (A → ℝ)) (a : A) :
    Sufficient L (contrast L a) :=
  (sufficient_iff L a _).mpr le_rfl

/-- The rank of the key differences is both necessary and attained.
This measures independent real coordinates, not the array payload of a
particular implementation. -/
theorem minimum_rank [FiniteDimensional ℝ V] (L : V →ₗ[ℝ] (A → ℝ))
    (a : A) (store : V →ₗ[ℝ] W) (ok : Sufficient L store) :
    finrank ℝ (LinearMap.range (contrast L a)) ≤ finrank ℝ (LinearMap.range store) := by
  have le : finrank ℝ (LinearMap.ker store) ≤ finrank ℝ (LinearMap.ker (contrast L a)) := Submodule.finrank_mono ((sufficient_iff L a store).mp ok)
  have eq₁ := (contrast L a).finrank_range_add_finrank_ker
  have eq₂ := store.finrank_range_add_finrank_ker
  omega

end IlmTheory.OpenPage
