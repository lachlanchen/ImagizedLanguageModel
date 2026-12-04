import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-! The masked writer's prototype is the sum of a free word table and a shared
linear readout of fixed spelling features. Vocabulary, features and prototype
coordinates are finite. Rows include the terminal event. -/

namespace IlmTheory.WordPrototype

open Matrix
open scoped BigOperators

variable {w f d : ℕ}

abbrev Words (w d : ℕ) := Matrix (Fin w) (Fin d) ℝ

noncomputable def effective (R : Words w d) (F : Words w f) (B : Words f d) : Words w d :=
  R + F * B

/-- Reassign all spelling features while preserving every effective word row. -/
theorem reassign (H : Words w d) (Q : Words w f) (B : Words f d) :
    effective (H - Q * B) Q B = H := sub_add_cancel _ _

/-- The same table suffices for any deterministic use of the tied rows,
including all rounds, ties and readout with remaining state fixed. -/
theorem inference_eq {Output : Type*} (readout : Words w d → Output)
    (R : Words w d) (F Q : Words w f) (B : Words f d) :
    readout (effective (effective R F B - Q * B) Q B) = readout (effective R F B) :=
  congrArg readout (reassign _ _ _)

/-- The effective table has this exact linear increment in both trainables. -/
theorem increment (R U : Words w d) (F : Words w f) (B V : Words f d) :
    effective (R + U) F (B + V) - effective R F B = U + F * V := by
  simp only [effective, Matrix.mul_add]
  abel

noncomputable def pairing (A B : Words w d) : ℝ := (A.transpose * B).trace

/-- With upstream Euclidean derivative G, the two parameter gradients are G and FᵀG. -/
theorem pullback (G U : Words w d) (F : Words w f) (V : Words f d) :
    pairing G (U + F * V) = pairing G U + pairing (F.transpose * G) V := by
  simp only [pairing, Matrix.mul_add, Matrix.trace_add, Matrix.transpose_mul,
    Matrix.transpose_transpose, Matrix.mul_assoc]

/-- Simultaneously stepping the two parameters induces the feature Gram update on H. -/
theorem sgd_increment (R G : Words w d) (F : Words w f) (B : Words f d) (η : ℝ) :
    effective (R - η • G) F (B - η • (F.transpose * G)) - effective R F B =
      -(η • (((1 : Words w w) + F * F.transpose) * G)) := by
  simp only [effective, Matrix.mul_sub, Matrix.mul_smul, Matrix.add_mul,
    Matrix.one_mul, Matrix.mul_assoc, smul_add]
  abel

noncomputable def atWord (j : Fin w) (v : Fin d → ℝ) : Words w d :=
  fun k col => if k = j then v col else 0

/-- A gradient supported on one word updates another by their feature dot product. -/
theorem impulse (F : Words w f) (j i : Fin w) (v : Fin d → ℝ) (k : Fin d) :
    (((1 : Words w w) + F * F.transpose) * atWord j v) i k =
      ((if i = j then 1 else 0) + ∑ a, F i a * F j a) * v k := by
  classical
  simp [Matrix.mul_apply, atWord, Matrix.one_apply, mul_ite]

theorem self_coefficient (F : Words w f) (j : Fin w) (v : Fin d → ℝ) (k : Fin d) :
    (((1 : Words w w) + F * F.transpose) * atWord j v) j k =
      (1 + ∑ a, (F j a)^2) * v k := by
  simpa [pow_two] using impulse F j j v k

theorem cross_coefficient (F : Words w f) (j i : Fin w) (h : i ≠ j)
    (v : Fin d → ℝ) (k : Fin d) :
    (((1 : Words w w) + F * F.transpose) * atWord j v) i k =
      (∑ a, F i a * F j a) * v k := by
  simpa [h] using impulse F j i v k

end IlmTheory.WordPrototype
