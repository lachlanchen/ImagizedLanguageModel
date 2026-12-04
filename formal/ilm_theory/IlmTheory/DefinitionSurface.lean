import IlmTheory.OpeningChoice
import IlmTheory.DictionaryThreshold

/-! # Training and decoding a word surface shared by several addresses -/

namespace IlmTheory.DefinitionSurface

open IlmTheory.Routes (endpointMass)
open IlmTheory.DictionaryThreshold (distance)
open scoped BigOperators

private theorem scale_fiber {I S : Type*} [Fintype I] [DecidableEq S]
    (k : ℝ) (p : I → ℝ) (f : I → S) (y : S) :
    endpointMass (fun i => k * p i) f y = k * endpointMass p f y := by
  unfold endpointMass
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by split_ifs <;> simp

/-- The pointer gate weights the sum of all matching source occurrences. The
generator can contribute to the very same word image. -/
theorem gated_surface {C G S : Type*} [Fintype C] [Fintype G] [DecidableEq S]
    (g : ℝ) (c : C → ℝ) (p : G → ℝ) (copy : C → S) (bank : G → S) (y : S) :
    endpointMass (Sum.elim (fun i => g*c i) (fun i => (1-g)*p i))
      (Sum.elim copy bank) y = g * endpointMass c copy y + (1-g) * endpointMass p bank y := by
  rw [IlmTheory.OpeningChoice.copy_bank_surface, scale_fiber, scale_fiber]

/-- Adding t to one softmax logit multiplies that address weight by exp t
before renormalization. Here p is its original probability, and h is p for a
matching address and zero otherwise. A is the whole branch's matching mass. -/
noncomputable def tilted (A h p t : ℝ) := (A + (Real.exp t - 1)*h) / (1 + (Real.exp t - 1)*p)

/-- This is the exact event mass after an additive single-logit perturbation
of a normalized branch, including all unchanged aliases of the target. -/
theorem softmax_address_tilt {I S : Type*} [Fintype I] [DecidableEq I] [DecidableEq S]
    (p : I → ℝ) (norm : ∑ i, p i = 1) (f : I → S) (j : I) (y : S) (t : ℝ) :
    let q := fun i => p i + (if i = j then (Real.exp t - 1)*p j else 0)
    endpointMass q f y / (∑ i, q i) =
      tilted (endpointMass p f y) (if f j = y then p j else 0) (p j) t := by
  classical
  dsimp only
  have mass : (∑ i, if f i = y then
      p i + (if i = j then (Real.exp t - 1)*p j else 0) else 0) =
      endpointMass p f y + (Real.exp t - 1)*(if f j = y then p j else 0) := by
    unfold endpointMass
    have delta : (∑ i : I, if i = j then (Real.exp t - 1)*(if f j = y then p j else 0)
                    else 0) = (Real.exp t - 1)*(if f j = y then p j else 0) := by simp
    rw [← delta, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    by_cases eq : i = j
    · subst i; split_ifs <;> simp_all
    · simp [eq]
  unfold tilted endpointMass at *
  rw [mass, Finset.sum_add_distrib, norm]
  simp

theorem branch_coordinate_derivative (A h p : ℝ) :
    HasDerivAt (tilted A h p) (h-A*p) 0 := by
  have he := (Real.hasDerivAt_exp (0:ℝ)).sub_const 1
  have hd := ((he.mul_const h).const_add A).div ((he.mul_const p).const_add 1)
    (by norm_num : (1:ℝ) + (Real.exp 0 - 1)*p ≠ 0)
  simpa [tilted] using hd

/-- Applies to either softmax. w is the branch gate and B is the other
branch's contribution. The formula stays defined if this branch has no match. -/
theorem surface_loss_address_derivative (w A B h p : ℝ) (pos : B+w*A ≠ 0) :
    HasDerivAt (fun t => -Real.log (B+w*tilted A h p t))
      ((w*A/(B+w*A))*p - w*h/(B+w*A)) 0 := by
  have hd := (((branch_coordinate_derivative A h p).const_mul w).const_add B).log
    (by simpa [tilted] using pos : B+w*tilted A h p 0 ≠ 0)
  convert hd.neg using 1
  simp [tilted]
  ring

/-- Increasing the copy-gate log odds by t reweights that whole branch by
exp t. Its log-loss gradient is prior copy probability minus posterior copy
responsibility. C and G are branch-conditional surface masses. -/
theorem surface_loss_gate_derivative (g C G : ℝ)
    (pos : g*C+(1-g)*G ≠ 0) :
    HasDerivAt
      (fun t => -Real.log (tilted (g*C+(1-g)*G) (g*C) g t))
      (g-g*C/(g*C+(1-g)*G)) 0 := by
  have hd := (branch_coordinate_derivative (g*C+(1-g)*G) (g*C) g).log
    (by simpa [tilted] using pos : tilted (g*C+(1-g)*G) (g*C) g 0 ≠ 0)
  convert hd.neg using 1
  simp [tilted]
  field_simp
  ring

/-- Every pooled maximizer is copied or maximizes the gated generator mass.
Retaining all generator ties and distinct copied keys thus preserves all MAP
ties, including the stop class. -/
theorem winner_in_shortlist {S : Type*} (base extra : S → ℝ) (copied : S → Prop)
    (nonneg : ∀ s, 0 ≤ extra s) (off : ∀ s, ¬copied s → extra s = 0)
    (y : S) (wins : ∀ s, base s + extra s ≤ base y + extra y) :
    copied y ∨ ∀ s, base s ≤ base y := by
  by_cases hc : copied y
  · exact Or.inl hc
  · refine Or.inr (fun s => ?_)
    have h := wins s
    rw [off y hc, add_zero] at h
    exact le_trans (le_add_of_nonneg_right (nonneg s)) h

/-- An address shortlist can fail at any depth. Each of n copies of one
surface has unit weight. All m distinct generator addresses have weight two.
Dividing every address by n+2m preserves both rankings. The pooled copy wins
for n>2 although every generator address precedes every copy address. -/
theorem arbitrarily_deep_address_failure (n m : Nat) (many : 2 < n) (j : Fin m) :
    let wt := Sum.elim (fun _ : Fin n => (1:ℝ)) (fun _ : Fin m => 2)
    let surface := Sum.elim (fun _ : Fin n => (none : Option (Fin m))) some
    endpointMass wt surface none = n ∧ endpointMass wt surface (some j) = 2 ∧
      endpointMass wt surface (some j) < endpointMass wt surface none ∧
      ∀ (i : Fin n) (k : Fin m), wt (.inl i) < wt (.inr k) := by
  dsimp only
  simp [IlmTheory.OpeningChoice.copy_bank_surface, endpointMass, many]

private theorem sublist_distance {W : Type} [DecidableEq W] {out ref : List W}
    (sub : out.Sublist ref) : distance ref out + out.length ≤ ref.length := by
  induction sub with
  | slnil => simp [distance]
  | @cons x y a _ ih =>
    have step : distance (a::y) x ≤ 1 + distance y x := by
      cases x with
      | nil => exact le_of_eq (levenshtein_cons_nil ..)
      | cons b bs =>
        rw [distance, levenshtein_cons_cons]
        exact min_le_left _ _
    simp only [List.length_cons]
    omega
  | @cons₂ x y a _ ih =>
    have step : distance (a::y) (a::x) ≤ distance y x := by
      rw [distance, levenshtein_cons_cons]
      apply le_trans (min_le_right _ _)
      apply le_trans (min_le_right _ _)
      simp [Levenshtein.defaultCost, distance]
    simp only [List.length_cons]
    omega

/-- Any stopped native output has at most budget words before EOS. Unwritable
target occurrences and excess length constrain edit distance even if scoring
and every refinement pass could be freely chosen. -/
theorem supported_edit_floor {W : Type} [DecidableEq W] (allowed : W → Bool)
    (ref out : List W) (budget : Nat) (vocab : ∀ w ∈ out, allowed w)
    (slots : out.length ≤ budget) :
    ref.length - min budget (ref.filter allowed).length ≤ distance ref out := by
  obtain ⟨z, hr, ho, bound, _⟩ :=
    IlmTheory.DictionaryThreshold.common_deletion_signature ref out _ (le_refl _)
  have hz : z.filter allowed = z := List.filter_eq_self.mpr (fun w hw => vocab w (ho.subset hw))
  have hs := hr.filter allowed
  rw [hz] at hs
  have hv := hs.length_le
  have hl := ho.length_le
  omega

/-- Deleting unsupported occurrences and keeping up to budget supported ones
attains the floor. Repeated words can reuse one source address. A zero budget
admits EOS first. The result is about the output alphabet, not learned scores. -/
theorem supported_edit_attained {W : Type} [DecidableEq W] (allowed : W → Bool)
    (ref : List W) (budget : Nat) :
    let best := (ref.filter allowed).take budget
    (∀ w ∈ best, allowed w = true) ∧ best.length ≤ budget ∧
      distance ref best = ref.length - min budget (ref.filter allowed).length := by
  dsimp only
  have short := List.take_sublist budget (ref.filter allowed)
  have vocab : ∀ w ∈ (ref.filter allowed).take budget, allowed w := fun w hw =>
    (List.mem_filter.mp (short.subset hw)).2
  have len : ((ref.filter allowed).take budget).length ≤ budget := by simp
  refine ⟨vocab, len, le_antisymm ?_ (supported_edit_floor allowed _ _ _ vocab len)⟩
  have h := sublist_distance (short.trans (List.filter_sublist ref))
  rw [List.length_take] at h
  omega

end IlmTheory.DefinitionSurface
