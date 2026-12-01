/-
Reading for meaning in one pass.

A fast reader does not decode a page sign by sign. The page is taken in as one field:
how many times each word form stands on it. Every layer of meaning (what the page is
about, what it feels like) is a readout of that one field against the images of the
layer's classes. These are the facts behind it.

* A passage enters every layer only through its field of counts, so one pass over
  the page serves all the layers, and the order of the pass does not matter.
* A reading of the gist survives words that are skipped: if the page favours one
  class over another by more than the skipped words could have contributed, it still
  favours it.
* It survives words that are misread, by the same kind of bound.
* The more words a page has in favour, the more may be skipped: the number that may
  be skipped grows in proportion to the length of the page.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.BigOperators.Group.List
import Mathlib.Data.List.Count
import Mathlib.Tactic

open scoped BigOperators

namespace IlmTheory.Gist

variable {W : Type*}

/-- **A layer reads the passage's field.** The fit of a class to a passage, the sum
over the passage's words of the class's image at each, is the sum over the distinct
words of how often the word stands there times the image: the passage enters only
through its field of counts. -/
theorem fit_is_a_readout_of_the_field [DecidableEq W] (passage : List W) (image : W → ℝ) :
    (passage.map image).sum = ∑ w in passage.toFinset, (passage.count w : ℝ) * image w := by
  rw [Finset.sum_list_map_count]
  refine Finset.sum_congr rfl (fun w _ => ?_)
  rw [nsmul_eq_mul]

/-- Two passages with the same field are read alike by every layer. -/
theorem same_field_same_reading [DecidableEq W] (p q : List W) (image : W → ℝ)
    (h : ∀ w, p.count w = q.count w) : (p.map image).sum = (q.map image).sum := by
  have hperm : p.Perm q := List.perm_iff_count.mpr h
  exact (hperm.map image).sum_eq

/-- **The gist survives skipped words.** `d w` is what word `w` adds to the fit of
one class over another. If the page as a whole favours the class by more than `B`
for every word skipped, and no skipped word adds more than `B`, the words that were
read still favour it. -/
theorem gist_survives_skipping [DecidableEq W] (page skipped : Finset W) (d : W → ℝ) (B : ℝ)
    (hsub : skipped ⊆ page) (hB : ∀ w ∈ skipped, d w ≤ B)
    (hmargin : B * skipped.card < ∑ w in page, d w) :
    0 < ∑ w in page \ skipped, d w := by
  have hsplit : ∑ w in page \ skipped, d w + ∑ w in skipped, d w = ∑ w in page, d w :=
    Finset.sum_sdiff hsub
  have hle : ∑ w in skipped, d w ≤ B * skipped.card := by
    calc ∑ w in skipped, d w ≤ ∑ _w in skipped, B := Finset.sum_le_sum hB
      _ = B * skipped.card := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]
  linarith

/-- **The gist survives misread words.** If the words in `misread` are taken for
others, each changing what it adds by at most `C`, and the rest are read as they
are, a page that favoured a class by more than `C` for every misread word still
favours it. -/
theorem gist_survives_misreading [DecidableEq W] (page misread : Finset W) (d d' : W → ℝ) (C : ℝ)
    (hsub : misread ⊆ page) (hC : ∀ w ∈ misread, |d' w - d w| ≤ C)
    (hsame : ∀ w ∈ page \ misread, d' w = d w)
    (hmargin : C * misread.card < ∑ w in page, d w) :
    0 < ∑ w in page, d' w := by
  have h1 : ∑ w in page, d' w = ∑ w in page \ misread, d' w + ∑ w in misread, d' w :=
    (Finset.sum_sdiff hsub).symm
  have h2 : ∑ w in page, d w = ∑ w in page \ misread, d w + ∑ w in misread, d w :=
    (Finset.sum_sdiff hsub).symm
  have h3 : ∑ w in page \ misread, d' w = ∑ w in page \ misread, d w :=
    Finset.sum_congr rfl hsame
  have h4 : ∑ w in misread, d w - ∑ w in misread, d' w ≤ C * misread.card := by
    rw [← Finset.sum_sub_distrib]
    calc ∑ w in misread, (d w - d' w) ≤ ∑ _w in misread, C :=
          Finset.sum_le_sum (fun w hw => by
            have := hC w hw
            have := neg_abs_le (d' w - d w)
            linarith)
      _ = C * misread.card := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]
  linarith

/-- **A longer page forgives more.** If every word of a page of `n` words adds at
least `m > 0` in favour of a class and none adds more than `B`, any `k` words with
`B * k < m * n` may be skipped: the number that may be skipped grows with the page. -/
theorem longer_page_forgives_more [DecidableEq W] (page skipped : Finset W) (d : W → ℝ) (m B : ℝ)
    (hsub : skipped ⊆ page) (hm : ∀ w ∈ page, m ≤ d w) (hB : ∀ w ∈ skipped, d w ≤ B)
    (hk : B * skipped.card < m * page.card) :
    0 < ∑ w in page \ skipped, d w := by
  refine gist_survives_skipping page skipped d B hsub hB (lt_of_lt_of_le hk ?_)
  calc m * page.card = ∑ _w in page, m := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]
    _ ≤ ∑ w in page, d w := Finset.sum_le_sum hm

end IlmTheory.Gist
