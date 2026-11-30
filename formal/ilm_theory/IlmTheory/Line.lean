/-
Reading a line whose signs are not cut apart.

A line is `n` columns of ink. A reading cuts it into pieces, one sign each, and its
score is the sum of the pieces' scores (how well the eye matches the piece to a sign,
plus what the sign costs). The number of ways to cut grows as `2 ^ (n - 1)`; the
table below is filled from left to right with one maximum per column and holds the
best score of all of them, with a reading that attains it.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Lattice
import Mathlib.Order.Bounds.Basic
import Mathlib.Tactic

namespace IlmTheory.Line

/-- The cuts of a reading of the first `n` columns: `cut s h` adds one more sign,
covering the columns from `i` to `j`. -/
inductive Cuts : ℕ → Type
  | start : Cuts 0
  | cut {i j : ℕ} (s : Cuts i) (h : i < j) : Cuts j

/-- The score of a reading is the sum of the scores of its pieces. -/
def score (w : ℕ → ℕ → ℝ) : {n : ℕ} → Cuts n → ℝ
  | _, .start => 0
  | j, @Cuts.cut i _ s _ => score w s + w i j

/-- The number of signs in a reading. -/
def signs : {n : ℕ} → Cuts n → ℕ
  | _, .start => 0
  | _, .cut s _ => signs s + 1

/-- What a filled table satisfies: nothing costs nothing; no earlier entry plus one
piece exceeds an entry; and every entry is reached from an earlier one by one piece. -/
structure Filled (w : ℕ → ℕ → ℝ) (best : ℕ → ℝ) : Prop where
  zero : best 0 = 0
  upper : ∀ i j, i < j → best i + w i j ≤ best j
  attained : ∀ j, 0 < j → ∃ i, i < j ∧ best j = best i + w i j

/-- No reading scores more than the table's entry. -/
theorem no_reading_beats_table {w : ℕ → ℕ → ℝ} {best : ℕ → ℝ} (hb : Filled w best) :
    ∀ {n : ℕ} (s : Cuts n), score w s ≤ best n
  | _, .start => by simp [score, hb.zero]
  | j, @Cuts.cut i _ s h => by
      have := no_reading_beats_table hb s
      have := hb.upper i j h
      simp only [score]
      linarith

/-- Some reading scores exactly the table's entry. -/
theorem table_is_a_reading {w : ℕ → ℕ → ℝ} {best : ℕ → ℝ} (hb : Filled w best) :
    ∀ n : ℕ, ∃ s : Cuts n, score w s = best n := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    rcases Nat.eq_zero_or_pos n with h0 | hpos
    · subst h0
      exact ⟨Cuts.start, by simp [score, hb.zero]⟩
    · obtain ⟨i, hi, e⟩ := hb.attained n hpos
      obtain ⟨s, hs⟩ := ih i hi
      exact ⟨Cuts.cut s hi, by simp [score, hs, e]⟩

/-- The table, filled from left to right: one maximum over the earlier columns. -/
noncomputable def table (w : ℕ → ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | j + 1 =>
      (Finset.range (j + 1)).attach.sup' ⟨⟨0, by simp⟩, by simp⟩
        (fun i => table w i.1 + w i.1 (j + 1))
termination_by j => j
decreasing_by exact Finset.mem_range.mp i.2

/-- The table filled from left to right is a filled table. -/
theorem table_filled (w : ℕ → ℕ → ℝ) : Filled w (table w) where
  zero := by rw [table]
  upper := by
    intro i j hij
    obtain ⟨k, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by omega⟩
    rw [table]
    exact Finset.le_sup' (fun i : {x // x ∈ Finset.range (k + 1)} => table w i.1 + w i.1 (k + 1))
      (Finset.mem_attach _ ⟨i, Finset.mem_range.mpr hij⟩)
  attained := by
    intro j hj
    obtain ⟨k, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by omega⟩
    obtain ⟨i, -, hi⟩ := Finset.exists_mem_eq_sup' (s := (Finset.range (k + 1)).attach)
      ⟨⟨0, by simp⟩, by simp⟩ (fun i => table w i.1 + w i.1 (k + 1))
    exact ⟨i.1, Finset.mem_range.mp i.2, by rw [table]; exact hi⟩

/-- **The best reading of a line.** The table's last entry is the largest score among
all the ways of cutting the line into signs, and one of them attains it. -/
theorem table_is_best (w : ℕ → ℕ → ℝ) (n : ℕ) :
    IsGreatest (Set.range (fun s : Cuts n => score w s)) (table w n) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨s, hs⟩ := table_is_a_reading (table_filled w) n
    exact ⟨s, hs⟩
  · rintro _ ⟨s, rfl⟩
    exact no_reading_beats_table (table_filled w) s

/-- A reading scores no less when every piece scores no less. -/
theorem score_mono {w w' : ℕ → ℕ → ℝ} (h : ∀ i j, w i j ≤ w' i j) :
    ∀ {n : ℕ} (s : Cuts n), score w s ≤ score w' s
  | _, .start => le_refl _
  | j, @Cuts.cut i _ s _ => by
      have := score_mono h s
      have := h i j
      simp only [score]
      linarith

/-- **More places to cut can only help.** Offering the reader more pieces (a piece
that was not allowed scores as low as one likes; allowing it raises its score) never
lowers the best total: the best reading with the larger choice is at least as good. -/
theorem table_mono {w w' : ℕ → ℕ → ℝ} (h : ∀ i j, w i j ≤ w' i j) (n : ℕ) :
    table w n ≤ table w' n := by
  obtain ⟨s, hs⟩ := table_is_a_reading (table_filled w) n
  calc table w n = score w s := hs.symm
    _ ≤ score w' s := score_mono h s
    _ ≤ table w' n := no_reading_beats_table (table_filled w') s

/-- A reading has at most as many signs as the line has columns. -/
theorem signs_le : ∀ {n : ℕ} (s : Cuts n), signs s ≤ n
  | _, .start => le_refl 0
  | j, @Cuts.cut i _ s h => by
      have := signs_le s
      simp only [signs]
      omega

/-- **Pieces of ink that cannot stand alone.** If every piece's score is at most
`-c` for a cost `c > 0` charged per sign, a reading with `k` signs scores at most
`-c * k`: charging each sign keeps the reader from cutting letters into crumbs. -/
theorem score_le_of_cost {w : ℕ → ℕ → ℝ} {c : ℝ} (hw : ∀ i j, w i j ≤ -c) :
    ∀ {n : ℕ} (s : Cuts n), score w s ≤ -c * signs s
  | _, .start => by simp [score, signs]
  | j, @Cuts.cut i _ s h => by
      have := score_le_of_cost hw s
      have := hw i j
      simp only [score, signs, Nat.cast_add, Nat.cast_one]
      linarith

/-- **Score per unit of ink.** If the score of a piece is its ink times a quality at
most `q`, any reading of the line scores at most `q` times the ink of the line: with
ink-weighted scores, cutting a piece in two cannot add credit. -/
theorem ink_weighted_bound {ink : ℕ → ℝ} {quality : ℕ → ℕ → ℝ} {q : ℝ}
    (hink : Monotone ink) (hq : ∀ i j, quality i j ≤ q) :
    ∀ {n : ℕ} (s : Cuts n),
      score (fun i j => (ink j - ink i) * quality i j) s ≤ q * (ink n - ink 0)
  | _, .start => by simp [score]
  | j, @Cuts.cut i _ s h => by
      have h1 := ink_weighted_bound hink hq s
      have h2 : (ink j - ink i) * quality i j ≤ (ink j - ink i) * q :=
        mul_le_mul_of_nonneg_left (hq i j) (sub_nonneg.mpr (hink h.le))
      simp only [score]
      nlinarith

end IlmTheory.Line
