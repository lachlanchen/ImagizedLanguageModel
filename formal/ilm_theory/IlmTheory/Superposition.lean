import Mathlib.Data.List.Perm
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Pi
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.Algebra.BigOperators.Ring

/-!
# Compressing a glyph stream: rearranging versus summing ink

Three ways to turn a stream of glyph images into fewer, larger tensors:

1. an **ordered reversible rearrangement** (tiling, space-to-depth). It is a
   bijection, so every task stays solvable (`rearrangement_lossless`) but no
   pixel is saved: it changes tensor shape, not information or input size;
2. **physical superposition** (adding ink layers on one plate). The plate is a
   multiset statistic: permuting the layers never changes it
   (`plate_perm_invariant`), so an order-sensitive task is unsolvable from the
   plate (`order_task_impossible`). Recovering the order of `k` distinct
   glyphs needs at least `k!` code words in addition to the plate
   (`order_code_lower`, `distinct_order_code`), i.e. `log₂ k!` bits;
   for binary layers the plate is not even injective on content
   (`binary_superposition_not_injective`);
3. under a **noise budget** σ, a distinction survives iff the two plates are
   more than `2σ` apart (`separated_decodes`, `close_confusable`).

Finally `Descriptor` proves the exact binning used by
`ilm/visual_lm/passage_selector.py` (`Print.descriptor`): first letter, last
letter and four bin means. For words of length ≤ 5 every letter is recoverable
from the descriptor; for every length 6–23 some bin averages two interior
letters, so transposing them leaves the reader's input unchanged
(`bin_transposition_invariant`). The measured collisions in the 73,694-word
training vocabulary (e.g. sacred/scared, silver/sliver, soldier/solider) are
exactly of this form.
-/

open Finset

set_option linter.unusedSectionVars false

namespace IlmTheory

/-! ## 1. Reversible rearrangement -/

theorem rearrangement_lossless {A B T : Type*} (e : A ≃ B) (task : A → T) :
    ∃ h : B → T, ∀ a, h (e a) = task a :=
  ⟨task ∘ e.symm, fun a => by simp⟩

/-! ## 2. Physical superposition -/

section Plate

variable {M : Type*} [AddCommMonoid M]

/-- The superposed plate of a stream of glyph layers. -/
def plate (l : List M) : M := l.sum

theorem plate_perm_invariant {l l' : List M} (h : l.Perm l') : plate l = plate l' :=
  h.sum_eq

/-- Summing two glyphs gives the same plate in either order. -/
theorem plate_swap (a b : M) : plate [a, b] = plate [b, a] := by
  simp [plate, add_comm]

/-- **No reader of a superposed plate solves an order-sensitive task.** -/
theorem order_task_impossible {T : Type*} (task : List M → T) (a b : M)
    (hne : task [a, b] ≠ task [b, a]) (f : M → T) :
    f (plate [a, b]) ≠ task [a, b] ∨ f (plate [b, a]) ≠ task [b, a] := by
  by_contra h
  push_neg at h
  apply hne
  rw [← h.1, ← h.2, plate_swap]

/-- **Least side information for order.** If `(plate, code)` determines the
stream on a set `S` of streams sharing a plate, the code alphabet must have at
least `|S|` symbols. -/
theorem order_code_lower {C : Type*} [Fintype C] [DecidableEq (List M)]
    (code : List M → C) (S : Finset (List M)) (p0 : M)
    (hplate : ∀ s ∈ S, plate s = p0)
    (hinj : ∀ s ∈ S, ∀ t ∈ S, plate s = plate t → code s = code t → s = t) :
    S.card ≤ Fintype.card C := by
  have := Finset.card_le_card_of_injOn code (t := Finset.univ) (fun _ _ => Finset.mem_univ _)
    (fun s hs t ht hst => hinj s hs t ht (by rw [hplate s hs, hplate t ht]) hst)
  simpa using this

/-- For `k` distinct glyphs, recovering their order from the plate needs at
least `k!` code words: `log₂ k!` bits beyond the superposition. -/
theorem distinct_order_code {C : Type*} [Fintype C] [DecidableEq M]
    (code : List M → C) (l : List M) (hl : l.Nodup)
    (hinj : ∀ s ∈ l.permutations, ∀ t ∈ l.permutations, code s = code t → s = t) :
    l.length.factorial ≤ Fintype.card C := by
  classical
  have hcard : l.permutations.toFinset.card = l.length.factorial := by
    rw [List.toFinset_card_of_nodup (List.nodup_permutations l hl), List.length_permutations]
  rw [← hcard]
  apply order_code_lower code l.permutations.toFinset (plate l)
  · intro s hs
    exact plate_perm_invariant (List.mem_permutations.mp (List.mem_toFinset.mp hs))
  · intro s hs t ht _ hc
    exact hinj s (List.mem_toFinset.mp hs) t (List.mem_toFinset.mp ht) hc

end Plate

lemma succ_lt_two_pow (k : ℕ) (hk : 2 ≤ k) : k + 1 < 2 ^ k := by
  induction k, hk using Nat.le_induction with
  | base => norm_num
  | succ n _ ih => rw [pow_succ]; omega

/-- **Summing binary layers loses content.** Any map from `k ≥ 2` binary
layers of `N ≥ 1` pixels to a plate with values `0..k` per pixel (in
particular the ink sum) has colliding inputs. -/
theorem binary_superposition_not_injective (k N : ℕ) (hk : 2 ≤ k) (hN : 1 ≤ N)
    (f : (Fin k → Fin N → Bool) → (Fin N → Fin (k + 1))) : ¬ Function.Injective f := by
  intro hf
  have h := Fintype.card_le_of_injective f hf
  simp only [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at h
  have h1 : (k + 1) ^ N < (2 ^ k) ^ N :=
    Nat.pow_lt_pow_left (succ_lt_two_pow k hk) (by omega)
  rw [← pow_mul, mul_comm, pow_mul] at h1
  omega

/-! ## 3. A noise or precision budget -/

section Noise

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Plates more than `2σ` apart are told apart by nearest-plate decoding. -/
theorem separated_decodes (P₁ P₂ o : E) (σ : ℝ) (hsep : 2 * σ < ‖P₁ - P₂‖)
    (ho : ‖o - P₁‖ ≤ σ) : ‖o - P₁‖ < ‖o - P₂‖ := by
  have tri : ‖P₁ - P₂‖ ≤ ‖o - P₁‖ + ‖o - P₂‖ := by
    calc ‖P₁ - P₂‖ = ‖(o - P₂) - (o - P₁)‖ := by congr 1; abel
      _ ≤ ‖o - P₂‖ + ‖o - P₁‖ := norm_sub_le _ _
      _ = _ := add_comm _ _
  linarith

/-- Plates within `2σ` admit one observation consistent with both, so no
decoder can separate them under that noise. -/
theorem close_confusable (P₁ P₂ : E) (σ : ℝ) (hclose : ‖P₁ - P₂‖ ≤ 2 * σ) :
    ∃ o : E, ‖o - P₁‖ ≤ σ ∧ ‖o - P₂‖ ≤ σ := by
  refine ⟨(1 / 2 : ℝ) • (P₁ + P₂), ?_, ?_⟩
  · have : (1 / 2 : ℝ) • (P₁ + P₂) - P₁ = (1 / 2 : ℝ) • (P₂ - P₁) := by
      calc (1 / 2 : ℝ) • (P₁ + P₂) - P₁ = (1 / 2 : ℝ) • (P₁ + P₂) - ((1 / 2 + 1 / 2 : ℝ) • P₁) := by
            norm_num
        _ = (1 / 2 : ℝ) • (P₂ - P₁) := by rw [add_smul, smul_add, smul_sub]; abel
    rw [this, norm_smul, norm_sub_rev]; norm_num; linarith
  · have : (1 / 2 : ℝ) • (P₁ + P₂) - P₂ = (1 / 2 : ℝ) • (P₁ - P₂) := by
      calc (1 / 2 : ℝ) • (P₁ + P₂) - P₂ = (1 / 2 : ℝ) • (P₁ + P₂) - ((1 / 2 + 1 / 2 : ℝ) • P₂) := by
            norm_num
        _ = (1 / 2 : ℝ) • (P₁ - P₂) := by rw [add_smul, smul_add, smul_sub]; abel
    rw [this, norm_smul]; norm_num; linarith

end Noise

/-! ## 4. The binning of the deployed English reader -/

namespace Descriptor

/-- `start = b·n // 4`, exactly as in `Print.descriptor`. -/
def binStart (n b : ℕ) : ℕ := b * n / 4

/-- `end = max(start + 1, (b+1)·n // 4)`. -/
def binEnd (n b : ℕ) : ℕ := max (binStart n b + 1) ((b + 1) * n / 4)

/-- For lengths 1–5 every bin is a single letter or ends on the last letter,
which the descriptor also stores separately: the descriptor determines the
whole word (given distinct letter shapes, which hold for all 52 letters). -/
theorem short_words_resolved :
    ∀ n, 1 ≤ n → n ≤ 5 → ∀ b, b < 4 →
      binEnd n b - binStart n b ≤ 1 ∨
        (binEnd n b - binStart n b = 2 ∧ binEnd n b = n) := by
  decide

/-- For every length 6–23 the descriptor averages two letters that are neither
the first nor the last. -/
theorem long_words_merge :
    ∀ n, 6 ≤ n → n ≤ 23 → ∃ b, b < 4 ∧ 1 ≤ binStart n b ∧ binEnd n b + 1 ≤ n ∧
      binStart n b + 2 ≤ binEnd n b := by
  decide

/-- Any permutation that moves letters only inside one index set leaves that
set's ink sum unchanged (the descriptor uses the mean, i.e. sum ÷ size). -/
theorem bin_transposition_invariant {M : Type*} [AddCommMonoid M] {n : ℕ}
    (g : Fin n → M) (s : Finset (Fin n)) (i j : Fin n) (hi : i ∈ s) (hj : j ∈ s)
    (t : Finset (Fin n)) (hst : i ∈ t ↔ j ∈ t) :
    (∑ k in s, g (Equiv.swap i j k) = ∑ k in s, g k) ∧
      (∑ k in t, g (Equiv.swap i j k) = ∑ k in t, g k) := by
  constructor
  · exact Equiv.Perm.sum_comp (Equiv.swap i j) s g (by
      intro x hx
      simp only [Set.mem_setOf_eq] at hx
      rcases Equiv.swap_apply_ne_self_iff.mp hx with ⟨_, h | h⟩ <;> subst h <;> assumption)
  · by_cases hit : i ∈ t
    · exact Equiv.Perm.sum_comp (Equiv.swap i j) t g (by
        intro x hx
        simp only [Set.mem_setOf_eq] at hx
        rcases Equiv.swap_apply_ne_self_iff.mp hx with ⟨_, h | h⟩ <;> subst h
        · exact hit
        · exact hst.mp hit)
    · have hjt : j ∉ t := fun h => hit (hst.mpr h)
      refine Finset.sum_congr rfl fun k hk => ?_
      have hki : k ≠ i := fun h => hit (h ▸ hk)
      have hkj : k ≠ j := fun h => hjt (h ▸ hk)
      rw [Equiv.swap_apply_of_ne_of_ne hki hkj]

/-- The concrete length-6 case: `sacred` and `scared` (positions 1 and 2
exchanged) have identical first letter, last letter and bin sums. -/
theorem six_letter_isomers {M : Type*} [AddCommMonoid M] (a b c d e f : M) :
    (a, f, a, b + c, d, e + f) = (a, f, a, c + b, d, e + f) := by
  rw [add_comm b c]

end Descriptor

end IlmTheory
