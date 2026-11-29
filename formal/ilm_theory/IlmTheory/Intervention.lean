import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Fintype.BigOperators

/-!
# Interventions that separate meaning, robustness and fidelity; capacity

* `blind_no_both_correct` : on a mirrored pair (same last words, same
  alternatives, an earlier premise changed so the correct choice reverses) a
  predictor that does not read the premise is right on at most one member.
* `both_correct_le_flips` : the number of both-correct pairs is at most the
  number of pairs on which the decision changes. Both-correct counts measure
  premise use, and any local count model scores exactly zero.
* `memorization_capacity`, `unmemorizable_labeling` : a predictor family indexed
  by `B` bits realises at most `2^B` distinct context→answer tables. When the
  target table is arbitrary (rote collocations that no feature predicts), a
  model with fewer description bits than the table cannot reproduce it. A count
  table stores the table directly; a small network must compress it.
-/

open Finset

namespace IlmTheory

theorem blind_no_both_correct {Ctx Opt A : Type*} (f : Ctx → Opt → A) (c : Ctx) (o : Opt)
    (a₁ a₂ : A) (hne : a₁ ≠ a₂) : ¬ (f c o = a₁ ∧ f c o = a₂) := by
  rintro ⟨h₁, h₂⟩
  exact hne (h₁.symm.trans h₂)

theorem both_correct_le_flips {Pair A : Type*} [DecidableEq A] (pairs : Finset Pair)
    (d₁ d₂ a₁ a₂ : Pair → A) (hrev : ∀ p ∈ pairs, a₁ p ≠ a₂ p) :
    (pairs.filter fun p => d₁ p = a₁ p ∧ d₂ p = a₂ p).card ≤
      (pairs.filter fun p => d₁ p ≠ d₂ p).card := by
  apply Finset.card_le_card
  intro p hp
  simp only [Finset.mem_filter] at hp ⊢
  refine ⟨hp.1, fun h => hrev p hp.1 ?_⟩
  rw [← hp.2.1, ← hp.2.2, h]

theorem memorization_capacity (B N K : ℕ) (f : Fin (2 ^ B) → (Fin N → Fin K)) :
    (Finset.univ.image f).card ≤ 2 ^ B := by
  simpa using Finset.card_image_le (s := (Finset.univ : Finset (Fin (2 ^ B)))) (f := f)

theorem unmemorizable_labeling (B N K : ℕ) (hlt : 2 ^ B < K ^ N)
    (f : Fin (2 ^ B) → (Fin N → Fin K)) : ∃ y : Fin N → Fin K, ∀ c, f c ≠ y := by
  by_contra h
  push_neg at h
  have hsurj : Function.Surjective f := fun y => h y
  have := Fintype.card_le_of_surjective f hsurj
  simp only [Fintype.card_fun, Fintype.card_fin] at this
  omega

end IlmTheory
