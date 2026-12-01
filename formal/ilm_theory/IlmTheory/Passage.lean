import Mathlib

/-!
# The meaning of a passage as the superposition of its signs

With `bag = k` the view mixer (`ilm/mixer.py`) lets each of the last `k` content signs met in a
passage say, by its own counts, how a question about the next sign has been answered after passages
in which it stood. What they say is added in the exponent: each sign's log odds less the log odds
before any of them, summed, on top of the log odds before. This is the owner's picture of the meaning
of a context as the superposition of the meanings of its signs, made exact:

* if the signs are independent given the answer, the odds of "yes" given all of them are the odds
  before, times the factor by which each sign alone moves them (`many_odds_multiply`), and in the
  exponent the shifts add (`many_evidence_adds_in_the_exponent`), in any order and for any number of
  signs;
* a sign whose estimate is the estimate before says nothing and changes nothing (`a_silent_sign_changes_nothing`);
* whatever the sum, the estimate is a probability, so the tree of questions stays a model of the next
  sign (`IlmTheory.Mixer.paths_sum_to_one`): superposing never needs a normalising sum over all signs.

When the signs are not independent the sum overcounts; the mixer's joining units, which weigh the
superposed evidence by three stretches of recency and as a mean and learn those weights while reading
(`IlmTheory.Mixer.unit_within_best_fixed_weights`), are what corrects for that.
-/

namespace IlmTheory.Passage

open Finset

/-- The odds of "yes" given many signs that are independent given the answer are the odds before,
times, for each sign, the odds given that sign alone over the odds before. `π`: probability of "yes"
before any sign; `a i`, `b i`: how likely sign `i` is to stand in the passage when the answer is yes,
and when it is no. -/
theorem many_odds_multiply {ι : Type*} (s : Finset ι) {π : ℝ} (a b : ι → ℝ) (hπ : 0 < π) (hπ' : π < 1)
    (hb : ∀ i ∈ s, 0 < b i) :
    (π * ∏ i in s, a i) / ((1 - π) * ∏ i in s, b i)
      = (π / (1 - π)) * ∏ i in s, (((π * a i) / ((1 - π) * b i)) / (π / (1 - π))) := by
  have h1 : 0 < 1 - π := by linarith
  have hf : ∀ i ∈ s, ((π * a i) / ((1 - π) * b i)) / (π / (1 - π)) = a i / b i := by
    intro i hi
    have := hb i hi
    field_simp
    ring
  rw [Finset.prod_congr rfl hf, Finset.prod_div_distrib]
  have hB : (∏ i in s, b i) ≠ 0 := Finset.prod_ne_zero_iff.mpr fun i hi => (hb i hi).ne'
  field_simp

/-- The same in the exponent: the log odds given all the signs are the log odds before, plus, for
each sign, what it alone adds to them. -/
theorem many_evidence_adds_in_the_exponent {ι : Type*} (s : Finset ι) {π : ℝ} (a b : ι → ℝ) (hπ : 0 < π)
    (hπ' : π < 1) (ha : ∀ i ∈ s, 0 < a i) (hb : ∀ i ∈ s, 0 < b i) :
    Real.log ((π * ∏ i in s, a i) / ((1 - π) * ∏ i in s, b i))
      = Real.log (π / (1 - π)) + ∑ i in s, (Real.log ((π * a i) / ((1 - π) * b i)) - Real.log (π / (1 - π))) := by
  have h1 : 0 < 1 - π := by linarith
  have hA : 0 < ∏ i in s, a i := Finset.prod_pos ha
  have hB : 0 < ∏ i in s, b i := Finset.prod_pos hb
  have each : ∀ i ∈ s, Real.log ((π * a i) / ((1 - π) * b i)) - Real.log (π / (1 - π)) = Real.log (a i) - Real.log (b i) := by
    intro i hi
    have hai := ha i hi
    have hbi := hb i hi
    rw [Real.log_div (by positivity) (by positivity), Real.log_mul hπ.ne' hai.ne', Real.log_mul h1.ne' hbi.ne',
      Real.log_div hπ.ne' h1.ne']
    ring
  rw [Finset.sum_congr rfl each, Finset.sum_sub_distrib, Real.log_div (by positivity) (by positivity),
    Real.log_mul hπ.ne' hA.ne', Real.log_mul h1.ne' hB.ne', Real.log_div hπ.ne' h1.ne',
    Real.log_prod s a fun i hi => (ha i hi).ne', Real.log_prod s b fun i hi => (hb i hi).ne']
  ring

/-- A sign that is as likely under either answer moves nothing: its factor is one. -/
theorem a_silent_sign_changes_nothing {π x : ℝ} (hπ : 0 < π) (hπ' : π < 1) (hx : 0 < x) :
    ((π * x) / ((1 - π) * x)) / (π / (1 - π)) = 1 := by
  have h1 : 0 < 1 - π := by linarith
  field_simp
  ring

end IlmTheory.Passage
