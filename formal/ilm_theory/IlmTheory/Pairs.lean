import Mathlib
import IlmTheory.Operators

/-!
# What pairs of signs say: a quadratic reading of the superposed image

`IlmTheory.Operators` shows that a score over collections of past signs is a linear reading of their
superposed image exactly when no two signs interact. The registered measurement of the text (E81) finds
that far signs do interact a little, in pairs, and that nothing measurable needs three of them together.
This file states what that leaves for a field of superposed images.

* **No term of three signs** (`PairsOnly`): the change that adding a sign makes is itself a score
  without interaction; equivalently the third difference of the score vanishes everywhere
  (`pairsOnly_iff_third_difference`).
* **It is exactly singles and pairs** (`pairsOnly_iff_singles_and_pairs`): a constant, a term for each
  sign present and a term for each pair of signs present, with the terms written out
  (`pairsOnly_explicit`: what a sign says alone, `single`, and what two say beyond that, `pairTerm`).
* **It is exactly a quadratic reading of the superposed image** (`pairsOnly_iff_quadratic_reading`): the
  same vector of counts that a linear unit reads, read once more through a symmetric matrix. No second
  memory of the past is needed, only a second reading of the one that is kept.
* **A field of `d` numbers holds pair terms of rank `d`** (`quadratic_reading_of_field`,
  `quadratic_reading_of_field_pairsOnly`): with an image for each sign, a quadratic reading of the
  summed images gives the pair of signs `a`, `b` the term `e a ⬝ᵥ M *ᵥ e b`.
* **What it adds and what it does not** (`quadratic_reads_agreement`, `cube_not_pairsOnly`): whether two
  past signs agree, which no sum reads, is read by a quadratic reading; a term of three signs is not.
-/

namespace IlmTheory.Pairs

open Matrix IlmTheory.Operators

section PairsOnly

variable {ι : Type*}

/-- A score over collections of past signs has no term of three signs when the change that adding a
sign makes is itself a score without interaction. -/
def PairsOnly (F : Multiset ι → ℝ) : Prop :=
  ∀ a : ι, NoInteraction fun h => F (a ::ₘ h) - F h

/-- The same said with differences: the third difference of the score vanishes everywhere. -/
theorem pairsOnly_iff_third_difference (F : Multiset ι → ℝ) :
    PairsOnly F ↔ ∀ (h : Multiset ι) (a b c : ι),
      F (a ::ₘ b ::ₘ c ::ₘ h) - F (b ::ₘ c ::ₘ h) - F (a ::ₘ c ::ₘ h) - F (a ::ₘ b ::ₘ h)
        + F (a ::ₘ h) + F (b ::ₘ h) + F (c ::ₘ h) - F h = 0 := by
  constructor
  · intro hF h a b c
    have h1 : (F (a ::ₘ b ::ₘ c ::ₘ h) - F (b ::ₘ c ::ₘ h)) - (F (a ::ₘ c ::ₘ h) - F (c ::ₘ h))
        = (F (a ::ₘ b ::ₘ h) - F (b ::ₘ h)) - (F (a ::ₘ h) - F h) := hF a h b c
    linarith
  · intro hF a h b c
    show (F (a ::ₘ b ::ₘ c ::ₘ h) - F (b ::ₘ c ::ₘ h)) - (F (a ::ₘ c ::ₘ h) - F (c ::ₘ h))
        = (F (a ::ₘ b ::ₘ h) - F (b ::ₘ h)) - (F (a ::ₘ h) - F h)
    linarith [hF h a b c]

/-- A score without interaction written out: its value on nothing, and for each sign present the change
that sign makes alone. -/
theorem no_interaction_explicit (F : Multiset ι → ℝ) (hF : NoInteraction F) (h : Multiset ι) :
    F h = F 0 + (h.map fun a => F {a} - F 0).sum := by
  have step : ∀ (h : Multiset ι) (a : ι), F (a ::ₘ h) - F h = F {a} - F 0 := by
    intro h a
    induction h using Multiset.induction with
    | empty => rfl
    | cons b h ih => rw [hF h a b, ih]
  induction h using Multiset.induction with
  | empty => simp
  | cons a h ih =>
    rw [Multiset.map_cons, Multiset.sum_cons]
    linear_combination ih + step h a

/-- What a sign says alone. -/
def single (F : Multiset ι → ℝ) (a : ι) : ℝ := F {a} - F 0

/-- What two signs say together beyond what each says alone. -/
def pairTerm (F : Multiset ι → ℝ) (a b : ι) : ℝ := F (a ::ₘ {b}) - F {b} - F {a} + F 0

/-- The order of the two signs does not matter. -/
theorem pairTerm_comm (F : Multiset ι → ℝ) (a b : ι) : pairTerm F a b = pairTerm F b a := by
  have e : (a ::ₘ ({b} : Multiset ι)) = b ::ₘ {a} := by
    rw [← Multiset.cons_zero b, ← Multiset.cons_zero a, Multiset.cons_swap]
  unfold pairTerm
  rw [e]
  ring

/-- The double sum over the signs present: every pair in both orders, and every sign with itself. -/
def pairSum (B : ι → ι → ℝ) (h : Multiset ι) : ℝ := (h.map fun a => (h.map (B a)).sum).sum

theorem pairSum_zero (B : ι → ι → ℝ) : pairSum B 0 = 0 := by simp [pairSum]

/-- A sign read in addition meets itself and, in both orders, everything already there. -/
theorem pairSum_cons (B : ι → ι → ℝ) (a : ι) (h : Multiset ι) :
    pairSum B (a ::ₘ h) = pairSum B h + B a a + (h.map (B a)).sum + (h.map fun x => B x a).sum := by
  unfold pairSum
  simp only [Multiset.map_cons, Multiset.sum_cons, Multiset.sum_map_add]
  ring

theorem pairSum_smul (c : ℝ) (B : ι → ι → ℝ) (h : Multiset ι) :
    pairSum (fun a b => c * B a b) h = c * pairSum B h := by
  unfold pairSum
  simp only [Multiset.sum_map_mul_left]

/-- With no term of three signs, a sign read in addition changes the score by what it says alone and by
its pair term with every sign already there. -/
theorem pairsOnly_step (F : Multiset ι → ℝ) (hF : PairsOnly F) (a : ι) (h : Multiset ι) :
    F (a ::ₘ h) = F h + single F a + (h.map (pairTerm F a)).sum := by
  have key := no_interaction_explicit (fun h => F (a ::ₘ h) - F h) (hF a) h
  have e : (h.map fun b => (fun h => F (a ::ₘ h) - F h) {b} - (fun h => F (a ::ₘ h) - F h) 0)
      = h.map (pairTerm F a) := by
    apply Multiset.map_congr rfl
    intro b _
    show (F (a ::ₘ {b}) - F {b}) - (F (a ::ₘ 0) - F 0) = F (a ::ₘ {b}) - F {b} - F {a} + F 0
    rw [Multiset.cons_zero]
    ring
  rw [e] at key
  have key' : F (a ::ₘ h) - F h = (F (a ::ₘ 0) - F 0) + (h.map (pairTerm F a)).sum := key
  rw [Multiset.cons_zero] at key'
  unfold single
  linarith

/-- The score written out: a constant, what each sign present says alone, and half the double sum of
the pair terms (each pair is met in both orders, and a sign's term with itself is taken back). -/
theorem pairsOnly_explicit (F : Multiset ι → ℝ) (hF : PairsOnly F) (h : Multiset ι) :
    F h = F 0 + (h.map fun a => single F a - 2⁻¹ * pairTerm F a a).sum + 2⁻¹ * pairSum (pairTerm F) h := by
  induction h using Multiset.induction with
  | empty => simp [pairSum]
  | cons a h ih =>
    have sym : (h.map fun x => pairTerm F x a) = h.map (pairTerm F a) :=
      Multiset.map_congr rfl fun x _ => pairTerm_comm F x a
    rw [pairsOnly_step F hF a h, ih, pairSum_cons, sym, Multiset.map_cons, Multiset.sum_cons]
    ring

/-- A score has no term of three signs exactly when it is a constant, a term for each sign present and a
symmetric term for each pair of signs present. -/
theorem pairsOnly_iff_singles_and_pairs (F : Multiset ι → ℝ) :
    PairsOnly F ↔ ∃ (c : ℝ) (w : ι → ℝ) (B : ι → ι → ℝ), (∀ a b, B a b = B b a) ∧
      ∀ h, F h = c + (h.map w).sum + pairSum B h := by
  constructor
  · intro hF
    refine ⟨F 0, fun a => single F a - 2⁻¹ * pairTerm F a a, fun a b => 2⁻¹ * pairTerm F a b,
      fun a b => by show 2⁻¹ * pairTerm F a b = 2⁻¹ * pairTerm F b a; rw [pairTerm_comm F a b], fun h => ?_⟩
    rw [pairSum_smul]
    exact pairsOnly_explicit F hF h
  · rintro ⟨c, w, B, -, hF⟩ a h b d
    show (F (a ::ₘ b ::ₘ d ::ₘ h) - F (b ::ₘ d ::ₘ h)) - (F (a ::ₘ d ::ₘ h) - F (d ::ₘ h))
        = (F (a ::ₘ b ::ₘ h) - F (b ::ₘ h)) - (F (a ::ₘ h) - F h)
    simp only [hF, pairSum_cons, Multiset.map_cons, Multiset.sum_cons]
    ring

end PairsOnly

/-! ## A second reading of the same superposed image -/

section Quadratic

variable {ι : Type*} [DecidableEq ι]

/-- The double sum over the signs present is a quadratic reading of the superposed image. -/
theorem pairSum_eq_quadratic [Fintype ι] (B : Matrix ι ι ℝ) (h : Multiset ι) :
    pairSum (fun a b => B a b) h = superposed h ⬝ᵥ (B *ᵥ superposed h) := by
  unfold pairSum
  have inner : (h.map fun a => (h.map fun b => B a b).sum) = h.map (B *ᵥ superposed h) := by
    apply Multiset.map_congr rfl
    intro a _
    rw [sum_is_reading_of_superposed]
    rfl
  rw [inner, sum_is_reading_of_superposed, dotProduct_comm]

/-- A score has no term of three signs exactly when it is a constant, a linear reading and a quadratic
reading of the superposed image: what pairs of signs say is held by the same sum of images that holds
what single signs say, read a second time. -/
theorem pairsOnly_iff_quadratic_reading [Fintype ι] (F : Multiset ι → ℝ) :
    PairsOnly F ↔ ∃ (c : ℝ) (w : ι → ℝ) (B : Matrix ι ι ℝ), B.IsSymm ∧
      ∀ h, F h = c + w ⬝ᵥ superposed h + superposed h ⬝ᵥ (B *ᵥ superposed h) := by
  rw [pairsOnly_iff_singles_and_pairs]
  constructor
  · rintro ⟨c, w, B, hB, hF⟩
    refine ⟨c, w, Matrix.of B, Matrix.IsSymm.ext fun i j => hB j i, fun h => ?_⟩
    rw [hF, sum_is_reading_of_superposed, ← pairSum_eq_quadratic]
    rfl
  · rintro ⟨c, w, B, hB, hF⟩
    refine ⟨c, w, fun a b => B a b, fun a b => hB.apply b a, fun h => ?_⟩
    rw [hF, sum_is_reading_of_superposed, pairSum_eq_quadratic]

/-- Whether two past signs agree, which no sum of a term for each sign reads
(`IlmTheory.Operators.additive_cannot_read_agreement`), is read by a quadratic reading of the
superposed image: two of the same sign score four, two different signs two. -/
theorem quadratic_reads_agreement (a b : ι) (hab : a ≠ b) :
    pairSum (fun x y : ι => if x = y then (1 : ℝ) else 0) (a ::ₘ {a}) = 4 ∧
    pairSum (fun x y : ι => if x = y then (1 : ℝ) else 0) (b ::ₘ {b}) = 4 ∧
    pairSum (fun x y : ι => if x = y then (1 : ℝ) else 0) (a ::ₘ {b}) = 2 := by
  have hba : b ≠ a := fun h => hab h.symm
  refine ⟨?_, ?_, ?_⟩
  · simp [pairSum]; norm_num
  · simp [pairSum]; norm_num
  · simp [pairSum, hab, hba]; norm_num

/-- A term of three signs is not held: the cube of how often a sign has been read has a third
difference of six. -/
theorem cube_not_pairsOnly (a : ι) : ¬ PairsOnly fun h : Multiset ι => ((h.count a : ℝ)) ^ 3 := by
  intro hF
  have h := (pairsOnly_iff_third_difference _).1 hF 0 a a a
  simp at h
  norm_num at h

end Quadratic

/-! ## A field of few numbers -/

section Field

variable {ι n : Type*}

/-- The field of a collection of signs: the sum of their images. -/
def field (e : ι → n → ℝ) (h : Multiset ι) : n → ℝ := (h.map e).sum

theorem field_cons (e : ι → n → ℝ) (a : ι) (h : Multiset ι) : field e (a ::ₘ h) = e a + field e h := by
  simp [field]

/-- A linear reading of the field is a term for each sign present. -/
theorem linear_reading_of_field [Fintype n] (e : ι → n → ℝ) (w : n → ℝ) (h : Multiset ι) :
    w ⬝ᵥ field e h = (h.map fun a => w ⬝ᵥ e a).sum := by
  induction h using Multiset.induction with
  | empty => simp [field]
  | cons a h ih => rw [field_cons, dotProduct_add, ih, Multiset.map_cons, Multiset.sum_cons]

/-- A quadratic reading of the field gives every pair of signs present the term `e a ⬝ᵥ M *ᵥ e b`: `d`
numbers hold pair terms of rank at most `d`, at the cost of `d * d` multiplications a reading. -/
theorem quadratic_reading_of_field [Fintype n] (e : ι → n → ℝ) (M : Matrix n n ℝ) (h : Multiset ι) :
    field e h ⬝ᵥ (M *ᵥ field e h) = pairSum (fun a b => e a ⬝ᵥ (M *ᵥ e b)) h := by
  induction h using Multiset.induction with
  | empty => simp [field, pairSum]
  | cons a h ih =>
    have l1 : (h.map fun b => e a ⬝ᵥ (M *ᵥ e b)).sum = e a ⬝ᵥ (M *ᵥ field e h) := by
      have := linear_reading_of_field e (vecMul (e a) M) h
      simp only [← dotProduct_mulVec] at this
      exact this.symm
    have l2 : (h.map fun x => e x ⬝ᵥ (M *ᵥ e a)).sum = field e h ⬝ᵥ (M *ᵥ e a) := by
      have := linear_reading_of_field e (M *ᵥ e a) h
      simp only [dotProduct_comm (M *ᵥ e a)] at this
      exact this.symm
    rw [pairSum_cons, field_cons, mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, ih, l1, l2]
    ring

/-- So a constant, a linear and a quadratic reading of the field has no term of three signs. -/
theorem quadratic_reading_of_field_pairsOnly [Fintype n] (e : ι → n → ℝ) (c : ℝ) (w : n → ℝ) (M : Matrix n n ℝ) :
    PairsOnly fun h => c + w ⬝ᵥ field e h + field e h ⬝ᵥ (M *ᵥ field e h) := by
  intro a h b d
  show ((c + w ⬝ᵥ field e (a ::ₘ b ::ₘ d ::ₘ h) + field e (a ::ₘ b ::ₘ d ::ₘ h) ⬝ᵥ (M *ᵥ field e (a ::ₘ b ::ₘ d ::ₘ h)))
        - (c + w ⬝ᵥ field e (b ::ₘ d ::ₘ h) + field e (b ::ₘ d ::ₘ h) ⬝ᵥ (M *ᵥ field e (b ::ₘ d ::ₘ h))))
      - ((c + w ⬝ᵥ field e (a ::ₘ d ::ₘ h) + field e (a ::ₘ d ::ₘ h) ⬝ᵥ (M *ᵥ field e (a ::ₘ d ::ₘ h)))
        - (c + w ⬝ᵥ field e (d ::ₘ h) + field e (d ::ₘ h) ⬝ᵥ (M *ᵥ field e (d ::ₘ h))))
      = ((c + w ⬝ᵥ field e (a ::ₘ b ::ₘ h) + field e (a ::ₘ b ::ₘ h) ⬝ᵥ (M *ᵥ field e (a ::ₘ b ::ₘ h)))
        - (c + w ⬝ᵥ field e (b ::ₘ h) + field e (b ::ₘ h) ⬝ᵥ (M *ᵥ field e (b ::ₘ h))))
      - ((c + w ⬝ᵥ field e (a ::ₘ h) + field e (a ::ₘ h) ⬝ᵥ (M *ᵥ field e (a ::ₘ h)))
        - (c + w ⬝ᵥ field e h + field e h ⬝ᵥ (M *ᵥ field e h)))
  simp only [quadratic_reading_of_field, linear_reading_of_field, pairSum_cons, Multiset.map_cons, Multiset.sum_cons]
  ring

end Field

end IlmTheory.Pairs
