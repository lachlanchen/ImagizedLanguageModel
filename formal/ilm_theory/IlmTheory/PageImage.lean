import IlmTheory.Tilt

/-!
# The page as one image (E34)

Every character `h` of a page says something about what comes next: a distribution
`q h` over the next character. The page as a whole is a histogram `w` over its
characters, an image. The fit of a candidate `y` to the page is one inner product
of that image with the candidate's own image `T · y`, where
`T h y = log (q h y / p₀ y)` and `p₀` is the base rate.

* `pageScore_add`, `pageScore_smul`, `pageScore_le` : the fit is linear in the
  page image, so two pages add and a page can be read in any order; it never
  exceeds the strongest single association.
* `log_pool_identity` : for every distribution `p`, the average divergence of `p`
  from the page's characters equals its divergence from the base rate tilted by
  the fit, minus the logarithm of the tilt's partition function.
* `log_pool_optimal`, `log_pool_attains` : so the tilted base rate is the one
  distribution closest, on average, to what the page's characters each predict.
  The page-image expert is not a heuristic: it is the minimiser.
-/

open Finset Real

set_option linter.unusedSectionVars false

namespace IlmTheory

variable {Y ι : Type*} [Fintype Y] [Fintype ι]

/-- Fit of candidate `y` to the page: the inner product of the page image `w` with
the candidate's topic image `fun h => T h y`. -/
def pageScore (w : ι → ℝ) (T : ι → Y → ℝ) (y : Y) : ℝ := ∑ h, w h * T h y

/-- Two page images add, and so do their fits. -/
theorem pageScore_add (w w' : ι → ℝ) (T : ι → Y → ℝ) (y : Y) :
    pageScore (fun h => w h + w' h) T y = pageScore w T y + pageScore w' T y := by
  simp only [pageScore, add_mul, Finset.sum_add_distrib]

/-- Scaling the page image scales the fit. -/
theorem pageScore_smul (a : ℝ) (w : ι → ℝ) (T : ι → Y → ℝ) (y : Y) :
    pageScore (fun h => a * w h) T y = a * pageScore w T y := by
  simp only [pageScore, mul_assoc, Finset.mul_sum]

/-- A normalised page image never fits a candidate better than its strongest
single association. -/
theorem pageScore_le (w : ι → ℝ) (T : ι → Y → ℝ) (y : Y) (M : ℝ) (hw : ∀ h, 0 ≤ w h)
    (hw1 : ∑ h, w h = 1) (hT : ∀ h, T h y ≤ M) : pageScore w T y ≤ M := by
  calc pageScore w T y ≤ ∑ h, w h * M :=
        Finset.sum_le_sum fun h _ => mul_le_mul_of_nonneg_left (hT h) (hw h)
    _ = M := by rw [← Finset.sum_mul, hw1, one_mul]

/-- **Identity of the log pool.** `w` is a normalised page image, `q h` what
character `h` predicts, `p₀` the base rate. For every distribution `p`, the
average divergence from the page's characters is the divergence from the tilted
base rate minus `log Z`. -/
theorem log_pool_identity (p p₀ : Y → ℝ) (q : ι → Y → ℝ) (w : ι → ℝ)
    (hp : ∀ y, 0 ≤ p y) (hp1 : ∑ y, p y = 1) (hp₀ : ∀ y, 0 < p₀ y) (hp₀1 : ∑ y, p₀ y = 1)
    (hq : ∀ h y, 0 < q h y) (hw1 : ∑ h, w h = 1) :
    ∑ h, w h * kl p (q h) =
      kl p (tilt p₀ (pageScore w fun h y => Real.log (q h y / p₀ y)))
        - Real.log (partition p₀ (pageScore w fun h y => Real.log (q h y / p₀ y))) := by
  set S := pageScore w fun h y => Real.log (q h y / p₀ y) with hS
  have hZ : 0 < partition p₀ S := partition_pos p₀ S (fun y => (hp₀ y).le) hp₀1
  have hSy : ∀ y, S y = ∑ h, w h * Real.log (q h y) - Real.log (p₀ y) := by
    intro y
    simp only [hS, pageScore]
    have : ∀ h, w h * Real.log (q h y / p₀ y) = w h * Real.log (q h y) - w h * Real.log (p₀ y) := by
      intro h
      rw [Real.log_div (hq h y).ne' (hp₀ y).ne']
      ring
    simp_rw [this]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hw1, one_mul]
  have hg : ∀ y, Real.log (tilt p₀ S y) = ∑ h, w h * Real.log (q h y) - Real.log (partition p₀ S) := by
    intro y
    unfold tilt
    rw [Real.log_div (mul_pos (hp₀ y) (Real.exp_pos _)).ne' hZ.ne',
      Real.log_mul (hp₀ y).ne' (Real.exp_pos _).ne', Real.log_exp, hSy y]
    ring
  have hterm : ∀ y, ∑ h, w h * (p y * Real.log (p y / q h y)) =
      p y * Real.log (p y / tilt p₀ S y) - p y * Real.log (partition p₀ S) := by
    intro y
    rcases (hp y).eq_or_lt with h0 | hpos
    · simp [← h0]
    · have hgpos : 0 < tilt p₀ S y := tilt_pos p₀ S (fun y => (hp₀ y).le) hp₀1 y (hp₀ y)
      rw [Real.log_div hpos.ne' hgpos.ne', hg y]
      have : ∀ h, w h * (p y * Real.log (p y / q h y)) =
          p y * Real.log (p y) * w h - p y * (w h * Real.log (q h y)) := by
        intro h
        rw [Real.log_div hpos.ne' (hq h y).ne']
        ring
      simp_rw [this]
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hw1, ← Finset.mul_sum]
      ring
  unfold kl
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hp1, one_mul]

/-- **No distribution is closer, on average, to what the page's characters
predict** than the tilted base rate: every `p` pays at least `-log Z`. -/
theorem log_pool_optimal (p p₀ : Y → ℝ) (q : ι → Y → ℝ) (w : ι → ℝ)
    (hp : ∀ y, 0 ≤ p y) (hp1 : ∑ y, p y = 1) (hp₀ : ∀ y, 0 < p₀ y) (hp₀1 : ∑ y, p₀ y = 1)
    (hq : ∀ h y, 0 < q h y) (hw1 : ∑ h, w h = 1) :
    -Real.log (partition p₀ (pageScore w fun h y => Real.log (q h y / p₀ y))) ≤
      ∑ h, w h * kl p (q h) := by
  rw [log_pool_identity p p₀ q w hp hp1 hp₀ hp₀1 hq hw1]
  have hpos := fun y => (hp₀ y).le
  have := gibbs p (tilt p₀ (pageScore w fun h y => Real.log (q h y / p₀ y))) hp
    (fun y => tilt_nonneg p₀ _ hpos hp₀1 y) (fun y _ => tilt_pos p₀ _ hpos hp₀1 y (hp₀ y)) hp1
    (tilt_sum p₀ _ hpos hp₀1).le
  linarith

/-- **The tilted base rate attains it.** -/
theorem log_pool_attains (p₀ : Y → ℝ) (q : ι → Y → ℝ) (w : ι → ℝ)
    (hp₀ : ∀ y, 0 < p₀ y) (hp₀1 : ∑ y, p₀ y = 1) (hq : ∀ h y, 0 < q h y) (hw1 : ∑ h, w h = 1) :
    ∑ h, w h * kl (tilt p₀ (pageScore w fun h y => Real.log (q h y / p₀ y))) (q h) =
      -Real.log (partition p₀ (pageScore w fun h y => Real.log (q h y / p₀ y))) := by
  have hpos := fun y => (hp₀ y).le
  rw [log_pool_identity _ p₀ q w (fun y => tilt_nonneg p₀ _ hpos hp₀1 y) (tilt_sum p₀ _ hpos hp₀1)
    hp₀ hp₀1 hq hw1]
  have hself : kl (tilt p₀ (pageScore w fun h y => Real.log (q h y / p₀ y)))
      (tilt p₀ (pageScore w fun h y => Real.log (q h y / p₀ y))) = 0 := by
    unfold kl
    refine Finset.sum_eq_zero fun y _ => ?_
    rw [div_self (tilt_pos p₀ _ hpos hp₀1 y (hp₀ y)).ne', Real.log_one, mul_zero]
  rw [hself, zero_sub]

end IlmTheory
