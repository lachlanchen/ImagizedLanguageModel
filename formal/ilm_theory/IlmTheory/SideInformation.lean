import IlmTheory.Memory

/-!
# What a glyph's shape can and cannot add (E12)

Given a character's identity, its clean image adds nothing about the next
character (`injective_no_excess`). What a shape *can* carry is information about
how the character behaves: its parameters θ (meaning class, sound series,
distribution). If the shape `S` influences the data `Y` only through θ
(`S → θ → Y`), then

* `log_sum` : the log-sum inequality `U log (U / V) ≤ ∑ u log (u / v)`;
* `kl_channel_le` : passing two distributions through the same channel never
  increases their KL divergence (data processing for relative entropy);
* `shape_information_bound` : the information the shape gives about the data is
  at most the information it gives about the parameters, `I(Y; S) ≤ I(θ; S)`.
  By `crossEntropy_eq` the Bayes learner's saving from seeing the shapes is
  exactly `I(Y; S)`. It is bounded however many observations `Y` contains, so
  per observation it decays like `1 / n`. A shape prior pays on rare and unseen
  characters and fades with data, as E4 measured.
* `chunk_cost` : reading `k ≥ 1` symbols per position cuts a cost
  `a n + b n²` by a factor between `k` and `k²`.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

variable {ι : Type*} [Fintype ι]

/-- **Log-sum inequality.** -/
theorem log_sum (u v : ι → ℝ) (hu : ∀ i, 0 ≤ u i) (hv : ∀ i, 0 ≤ v i)
    (hs : ∀ i, 0 < u i → 0 < v i) :
    (∑ i, u i) * Real.log ((∑ i, u i) / ∑ i, v i) ≤ ∑ i, u i * Real.log (u i / v i) := by
  have hU0 : 0 ≤ ∑ i, u i := Finset.sum_nonneg fun i _ => hu i
  rcases hU0.lt_or_eq with hU | hU
  · have hV : 0 < ∑ i, v i := by
      by_contra h
      have hV0 : ∑ i, v i = 0 := le_antisymm (not_lt.mp h) (Finset.sum_nonneg fun i _ => hv i)
      have hz := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hv i)).1 hV0
      have hu0 : ∀ i, u i = 0 := fun i => by
        rcases (hu i).lt_or_eq with h' | h'
        · exact absurd (hz i (Finset.mem_univ i)) (hs i h').ne'
        · exact h'.symm
      simp [hu0] at hU
    have hc : 0 < (∑ j, u j) / ∑ j, v j := div_pos hU hV
    have key : ∀ i, u i - v i * ((∑ j, u j) / ∑ j, v j) ≤
        u i * Real.log (u i / v i) - u i * Real.log ((∑ j, u j) / ∑ j, v j) := by
      intro i
      have hg := gibbs_term (hu i) (mul_nonneg (hv i) hc.le)
        (fun h => mul_pos (hs i h) hc)
      rcases (hu i).lt_or_eq with h' | h'
      · have hvi := hs i h'
        have : Real.log (u i / (v i * ((∑ j, u j) / ∑ j, v j))) =
            Real.log (u i / v i) - Real.log ((∑ j, u j) / ∑ j, v j) := by
          rw [← div_div, Real.log_div (div_pos h' hvi).ne' hc.ne']
        rw [this, mul_sub] at hg
        exact hg
      · rw [← h'] at hg ⊢
        simp only [zero_mul, zero_sub, sub_zero] at hg ⊢
        linarith [mul_nonneg (hv i) hc.le]
    have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => key i
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul] at hsum
    have e : (∑ i, v i) * ((∑ j, u j) / ∑ j, v j) = ∑ j, u j := by field_simp
    rw [e, sub_self] at hsum
    linarith
  · have hu0 : ∀ i, u i = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hu i)).1 hU.symm |> fun h i => h i (Finset.mem_univ i)
    simp [hu0]

/-- **Data processing for relative entropy.** -/
theorem kl_channel_le {Y : Type*} [Fintype Y] (a b : ι → ℝ) (β : ι → Y → ℝ)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i) (hs : ∀ i, 0 < a i → 0 < b i)
    (hβ : ∀ i y, 0 ≤ β i y) (hβ1 : ∀ i, ∑ y, β i y = 1) :
    kl (fun y => ∑ i, a i * β i y) (fun y => ∑ i, b i * β i y) ≤ kl a b := by
  unfold kl
  have step : ∀ y, (∑ i, a i * β i y) * Real.log ((∑ i, a i * β i y) / ∑ i, b i * β i y)
      ≤ ∑ i, a i * β i y * Real.log (a i / b i) := by
    intro y
    have h := log_sum (fun i => a i * β i y) (fun i => b i * β i y)
      (fun i => mul_nonneg (ha i) (hβ i y)) (fun i => mul_nonneg (hb i) (hβ i y))
      (fun i h => by
        have h' : 0 < a i * β i y := h
        have ha' : 0 < a i := lt_of_le_of_ne (ha i) (fun e => by rw [← e, zero_mul] at h'; exact lt_irrefl _ h')
        have hβ' : 0 < β i y := lt_of_le_of_ne (hβ i y) (fun e => by rw [← e, mul_zero] at h'; exact lt_irrefl _ h')
        exact mul_pos (hs i ha') hβ')
    refine h.trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_))
    show a i * β i y * Real.log (a i * β i y / (b i * β i y)) = a i * β i y * Real.log (a i / b i)
    rcases (ha i).lt_or_eq with _ha' | ha'
    · rcases (hβ i y).lt_or_eq with hβ' | hβ'
      · rw [mul_div_mul_right _ _ hβ'.ne']
      · rw [← hβ']; simp
    · rw [← ha']; simp
  calc ∑ y, (∑ i, a i * β i y) * Real.log ((∑ i, a i * β i y) / ∑ i, b i * β i y)
      ≤ ∑ y, ∑ i, a i * β i y * Real.log (a i / b i) := Finset.sum_le_sum fun y _ => step y
    _ = ∑ i, a i * Real.log (a i / b i) * ∑ y, β i y := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun y _ => by ring
    _ = ∑ i, a i * Real.log (a i / b i) := by simp [hβ1]

/-- **The shape tells the learner no more about the data than about the
parameters.** With `w s = p(s)`, `post s = p(θ | s)`, `π = p(θ)` and a channel
`β θ = p(y | θ)` that does not depend on `s` (the Markov chain `S → θ → Y`), the
left side is `I(Y; S)` and the right side is `I(θ; S)`. -/
theorem shape_information_bound {S Y : Type*} [Fintype S] [Fintype Y] (w : S → ℝ)
    (post : S → ι → ℝ) (π : ι → ℝ) (β : ι → Y → ℝ) (hw : ∀ s, 0 ≤ w s)
    (hpost : ∀ s i, 0 ≤ post s i) (hπ : ∀ i, 0 < π i) (hβ : ∀ i y, 0 ≤ β i y)
    (hβ1 : ∀ i, ∑ y, β i y = 1) :
    ∑ s, w s * kl (fun y => ∑ i, post s i * β i y) (fun y => ∑ i, π i * β i y)
      ≤ ∑ s, w s * kl (post s) π :=
  Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left
    (kl_channel_le (post s) π β (hpost s) (fun i => (hπ i).le) (fun i _ => hπ i) hβ hβ1) (hw s)

/-- **Reading k symbols per position.** A cost `a n + b n²` falls by a factor
between `k` and `k²`. -/
theorem chunk_cost (a b n k : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hn : 0 ≤ n) (hk : 1 ≤ k) :
    (a * n + b * n ^ 2) / k ^ 2 ≤ a * (n / k) + b * (n / k) ^ 2 ∧
      a * (n / k) + b * (n / k) ^ 2 ≤ (a * n + b * n ^ 2) / k := by
  have hk0 : 0 < k := lt_of_lt_of_le one_pos hk
  have hkk : k ≤ k ^ 2 := by nlinarith
  constructor
  · rw [div_pow, add_div]
    have : a * n / k ^ 2 ≤ a * (n / k) := by
      rw [mul_div_assoc]
      exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left hn hk0 hkk) ha
    have h2 : b * n ^ 2 / k ^ 2 = b * (n ^ 2 / k ^ 2) := by ring
    linarith
  · rw [div_pow, add_div]
    have h1 : a * (n / k) = a * n / k := by ring
    have h2 : b * (n ^ 2 / k ^ 2) ≤ b * n ^ 2 / k := by
      rw [mul_div_assoc]
      exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (sq_nonneg n) hk0 hkk) hb
    linarith

end IlmTheory
