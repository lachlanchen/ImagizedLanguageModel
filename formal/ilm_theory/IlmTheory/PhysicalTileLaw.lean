import IlmTheory.RasterEscape

/-! Positive learned residuals on the entire native 32×32 raster space. -/
namespace IlmTheory.PhysicalTileLaw

open scoped NNReal BigOperators
open IlmTheory.RasterEscape (Byte ByteLaw mass)

/-- Subtracting the prefix-determined predictor permutes the entire byte
alphabet. The decoder adds the same predictor to the residual, modulo 256. -/
theorem residual_total (pred : Byte) (p : Byte → ℝ≥0) (h : ∑ d, p d = 1) :
    ∑ b, p (b - pred) = 1 := by
  let shift : Byte ≃ Byte :=
    { toFun := fun b => b - pred
      invFun := fun d => d + pred
      left_inv := fun b => sub_add_cancel b pred
      right_inv := fun d => add_sub_cancel_right d pred }
  exact (Equiv.sum_comp shift p).trans h

/-- Strictly positive byte conditionals give strictly positive probability
to every concrete raster, including ink never observed in FIT. -/
theorem path_pos (q : ByteLaw) (h : ∀ p b, 0 < q.next p b) (hist raster : List Byte) :
    0 < mass q hist raster := by
  induction raster generalizing hist with
  | nil => simp [mass]
  | cons b rest ih => exact mul_pos (h hist b) (ih (hist ++ [b]))

/-- One literal first byte bounds every nonempty physical image. -/
theorem first_literal_cap (q : ByteLaw) (first : ∀ b, q.next [] b = 1/256)
    (b : Byte) (tail : List Byte) : mass q [] (b :: tail) ≤ 1/256 := by
  have bound := IlmTheory.RasterEscape.path_le_prefix q [] [b] tail
  simpa [mass, first] using bound

/-- For any zero-empirical-mass tile, some bank tile strictly beats its complete
mixed slot probability. Bank tiles may get different positive image masses. -/
theorem bank_beats_zero {K : Type*} (bank : Finset K) (p image : K → ℝ)
    (nonneg : ∀ k, 0 ≤ p k) (img_nonneg : ∀ k, 0 ≤ image k)
    (total : ∑ k ∈ bank, p k = 1) (card : bank.card ≤ 2967)
    (k : K) (outside : p k = 0) (cap : image k ≤ 1/256) :
    ∃ w ∈ bank, (1023*p k + image k)/1024 < (1023*p w + image w)/1024 := by
  classical
  have ne : bank.Nonempty := by
    by_contra h
    simp [Finset.not_nonempty_iff_eq_empty.mp h] at total
  obtain ⟨w, hw, top⟩ := Finset.exists_max_image bank p ne
  have bound : (1 : ℝ) ≤ (bank.card : ℝ) * p w := by
    calc 1 = ∑ j ∈ bank, p j := total.symm
         _ ≤ ∑ _ ∈ bank, p w := Finset.sum_le_sum (fun j hj => top j hj)
         _ = _ := by simp
  have card' : (bank.card : ℝ) ≤ 2967 := by exact_mod_cast card
  have floor := bound.trans (mul_le_mul_of_nonneg_right card' (nonneg w))
  refine ⟨w, hw, ?_⟩
  rw [outside]
  linarith [img_nonneg w]

/-- Within the bank an empirical gap greater than this threshold survives
the learned image correction. Equal empirical masses can be reordered. -/
theorem gap_preserved (p₁ p₂ e₁ e₂ : ℝ) (pos : 0 ≤ e₁) (cap : e₂ ≤ 1/256)
    (gap : 1/(256*1023) < p₁-p₂) :
    (1023*p₂+e₂)/1024 < (1023*p₁+e₁)/1024 := by
  norm_num at gap
  linarith

end IlmTheory.PhysicalTileLaw
