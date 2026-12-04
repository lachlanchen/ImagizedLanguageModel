import IlmTheory.Free

/-!
# Greedy translation with votes from retrieved strings

Fix a pictured source and its retrieved strings. Every matching position votes for the
following glyph, or for EOS at the end of a string. Positions that paint the same glyph
share a branch. The base writer contributes mass `α`, even when no position matches.

The stopping certificate takes the finite set of translations supported by **this source**
as a premise. At each live prefix, one admissible branch must beat every inadmissible
branch. Several admissible branches may tie. Membership in the retrieved corpus on its
own supplies no semantic premise.
-/

namespace IlmTheory.RetrievedTranslation

open Finset

variable {R G : Type*}

/-- `none` is EOS. Zero weights accommodate addresses that do not match this prefix. -/
structure Votes (R G : Type*) where
  paint : R → Option G
  weight : R → ℝ
  nonneg : ∀ r, 0 ≤ weight r

/-- All matching cursors in one retrieved string, including its end cursor. The test
can compare the entire left context to the emitted prefix, or match a suffix of it. -/
def matchingCursors (text : List G) (test : List G → Bool) : Finset (Fin (text.length + 1)) :=
  univ.filter fun i => test (text.take i.val)

/-- Divide a neighbor's weight equally among its matching occurrences. -/
noncomputable def share [DecidableEq R] (hits : Finset R) (w : ℝ) (r : R) : ℝ :=
  if r ∈ hits then w / hits.card else 0

theorem sum_share [Fintype R] [DecidableEq R] (hits : Finset R) (w : ℝ) :
    ∑ r, share hits w r = if hits.Nonempty then w else 0 := by
  classical
  by_cases h : hits.Nonempty
  · have hn : (hits.card : ℝ) ≠ 0 := by exact_mod_cast h.card_ne_zero
    simp only [share, if_pos h, ← Finset.sum_filter]
    simp [nsmul_eq_mul, hn, mul_div_cancel₀, mul_comm]
  · simp [Finset.not_nonempty_iff_eq_empty.mp h, share]

/-- A concrete address consists of an example and its cursor. The end cursor paints EOS.
The test may depend on the observed prefix through its closure. -/
noncomputable def fromStrings {E : Type*} (text : E → List G) (mass : E → ℝ)
    (hm : ∀ e, 0 ≤ mass e) (test : List G → Bool) :
    Votes ((e : E) × Fin ((text e).length + 1)) G where
  paint r := (text r.1)[r.2.val]?
  weight r := share (matchingCursors (text r.1) test) (mass r.1) r.2
  nonneg r := by
    simp only [share]
    split
    · exact div_nonneg (hm _) (Nat.cast_nonneg _)
    · exact le_rfl

def total [Fintype R] (v : Votes R G) : ℝ := ∑ r, v.weight r

/-- Only neighbors with a matching occurrence contribute their example mass to S.
Many matches in the same retrieved example still contribute its mass just once. -/
theorem total_fromStrings {E : Type*} [Fintype E] (text : E → List G) (mass : E → ℝ)
    (hm : ∀ e, 0 ≤ mass e) (test : List G → Bool) :
    total (fromStrings text mass hm test) =
      ∑ e, if (matchingCursors (text e) test).Nonempty then mass e else 0 := by
  classical
  unfold total
  change ∑ r ∈ univ.sigma (fun e => (univ : Finset (Fin ((text e).length + 1)))),
    (fromStrings text mass hm test).weight r = _
  rw [Finset.sum_sigma]
  apply Finset.sum_congr rfl
  intro e _
  simpa only [fromStrings] using sum_share (matchingCursors (text e) test) (mass e)

section Scores

variable [Fintype R] [DecidableEq G]

noncomputable def vote (v : Votes R G) : Option G → ℝ := Free.pooled v.paint v.weight

noncomputable def score (v : Votes R G) (base : Option G → ℝ) (α : ℝ)
    (g : Option G) : ℝ := (vote v g + α * base g) / (total v + α)

omit [DecidableEq G] in
private theorem denom_pos (v : Votes R G) {α : ℝ} (h : 0 < α) : 0 < total v + α :=
  add_pos_of_nonneg_of_pos (sum_nonneg fun r _ => v.nonneg r) h

theorem score_sum [Fintype G] (v : Votes R G) (base : Option G → ℝ)
    (hb : ∑ g, base g = 1) {α : ℝ} (ha : 0 < α) : ∑ g, score v base α g = 1 := by
  simp only [score, ← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, hb, mul_one,
    vote, Free.pooled_sum, total]
  exact div_self (denom_pos v ha).ne'

/-- The smoothed law keeps a fixed fraction of every base probability, EOS included. -/
theorem base_floor (v : Votes R G) (base : Option G → ℝ) {α : ℝ} (ha : 0 < α)
    (g : Option G) : α * base g / (total v + α) ≤ score v base α g :=
  div_le_div_of_nonneg_right (le_add_of_nonneg_left (Free.pooled_nonneg _ _ v.nonneg g))
    (denom_pos v ha).le

theorem score_nonneg (v : Votes R G) (base : Option G → ℝ) (hb : ∀ g, 0 ≤ base g)
    {α : ℝ} (ha : 0 < α) (g : Option G) : 0 ≤ score v base α g :=
  (div_nonneg (mul_nonneg ha.le (hb g)) (denom_pos v ha).le).trans (base_floor v base ha g)

/-- If every retrieved address abstains, the distribution reduces to the base law. -/
theorem no_votes (v : Votes R G) (base : Option G → ℝ) {α : ℝ} (ha : 0 < α)
    (abstain : ∀ r, v.weight r = 0) (g : Option G) : score v base α g = base g := by
  simp [score, vote, Free.pooled, total, abstain, ha.ne', mul_div_cancel_left₀]

/-- The pooled vote difference must pay for the competitor's weighted base advantage. -/
theorem beats_iff (v : Votes R G) (base : Option G → ℝ) {α : ℝ} (ha : 0 < α)
    (a b : Option G) : score v base α b < score v base α a ↔
      α * (base b - base a) < vote v a - vote v b := by
  unfold score
  rw [div_lt_div_right (denom_pos v ha), mul_sub]
  constructor <;> intro h <;> linarith

/-- Comparing painted branches permits several individually weak occurrences to win together. -/
theorem choose_of_margin (v : Votes R G) (base : Option G → ℝ) {α : ℝ} (ha : 0 < α)
    (chosen a : Option G) (best : ∀ b, score v base α b ≤ score v base α chosen)
    (lead : ∀ b, b ≠ a → α * (base b - base a) < vote v a - vote v b) : chosen = a := by
  by_contra hn
  exact (not_lt_of_ge (best a)) ((beats_iff v base ha a chosen).2 (lead chosen hn))

end Scores

/-- A live prefix can still be completed to a member of the supported set. -/
def Live (tree : Finset (List G)) (p : List G) : Prop := ∃ tail, p ++ tail ∈ tree

/-- A valid EOS ends at an accepted node. A valid glyph leads to another live prefix. -/
def Allowed (tree : Finset (List G)) (p : List G) : Option G → Prop
  | none => p ∈ tree
  | some g => Live tree (p ++ [g])

/-- Fuel counts additional glyphs. At zero the decoder must still emit EOS to succeed. -/
def stopped (choose : List G → Option G) (p : List G) : ℕ → Option (List G)
  | 0 => match choose p with
    | none => some p
    | some _ => none
  | n + 1 => match choose p with
    | none => some p
    | some g => stopped choose (p ++ [g]) n

private theorem stop_of_allowed (tree : Finset (List G)) (choose : List G → Option G) (depth : ℕ)
    (bound : ∀ t ∈ tree, t.length ≤ depth)
    (safe : ∀ p, Live tree p → Allowed tree p (choose p)) (fuel : ℕ) (p : List G)
    (live : Live tree p) (room : depth ≤ p.length + fuel) :
    ∃ t ∈ tree, stopped choose p fuel = some t := by
  induction fuel generalizing p with
  | zero =>
    have hs := safe p live
    cases he : choose p with
    | none => exact ⟨p, by simpa [he, Allowed] using hs, by simp [stopped, he]⟩
    | some g =>
      rw [he] at hs
      obtain ⟨tail, ht⟩ := hs
      have h := bound _ ht
      simp at h
      omega
  | succ n ih =>
    have hs := safe p live
    cases he : choose p with
    | none => exact ⟨p, by simpa [he, Allowed] using hs, by simp [stopped, he]⟩
    | some g =>
      rw [he] at hs
      obtain ⟨t, ht, hr⟩ := ih (p ++ [g]) hs (by simp; omega)
      exact ⟨t, ht, by rw [stopped, he]; exact hr⟩

/-- A strict aggregate margin against every *unsupported* continuation at each live
prefix guarantees an actual EOS and membership by the maximum glyph depth. -/
theorem stopped_of_margins [Fintype R] [DecidableEq G] (tree : Finset (List G))
    (nonempty : tree.Nonempty) (depth : ℕ) (bound : ∀ t ∈ tree, t.length ≤ depth)
    (votes : List G → Votes R G) (base : List G → Option G → ℝ) {α : ℝ} (ha : 0 < α)
    (choose : List G → Option G)
    (best : ∀ p b, score (votes p) (base p) α b ≤ score (votes p) (base p) α (choose p))
    (margin : ∀ p, Live tree p → ∃ a, Allowed tree p a ∧ ∀ b, ¬ Allowed tree p b →
        α * (base p b - base p a) < vote (votes p) a - vote (votes p) b) :
    ∃ t ∈ tree, t.length ≤ depth ∧ stopped choose [] depth = some t := by
  have safe : ∀ p, Live tree p → Allowed tree p (choose p) := by
    intro p live
    obtain ⟨a, _, hm⟩ := margin p live
    by_contra bad
    exact (not_lt_of_ge (best p a)) ((beats_iff _ _ ha a _).2 (hm _ bad))
  obtain ⟨t, ht⟩ := nonempty
  obtain ⟨y, hy, hs⟩ := stop_of_allowed tree choose depth bound safe depth []
    ⟨t, by simpa using ht⟩ (by simp)
  exact ⟨y, hy, bound y hy, hs⟩

/-- Two addresses painting the same glyph can defeat a heavier individual EOS vote
after smoothing, for every positive smoothing weight on the uniform binary base. -/
theorem duplicates_can_win {α : ℝ} (ha : 0 < α) :
    ∃ v : Votes (Fin 3) Unit,
      v.paint 0 = some () ∧ v.paint 1 = some () ∧ v.paint 2 = none ∧
      v.weight 0 < v.weight 2 ∧ v.weight 1 < v.weight 2 ∧
      score v (fun _ => 1 / 2) α none < score v (fun _ => 1 / 2) α (some ()) := by
  obtain ⟨w, hn, hsum, hmaj, h0, h1⟩ := Free.alias_split_loses_greedy
  let v : Votes (Fin 3) Unit := ⟨![some (), some (), none], w, hn⟩
  refine ⟨v, rfl, rfl, rfl, h0, h1, (beats_iff v _ ha _ _).2 ?_⟩
  simp only [Fin.sum_univ_three] at hsum
  simp [vote, Free.pooled, Finset.sum_filter, Fin.sum_univ_three, v]
  linarith

/-! ## A teacher-forced gain with premature EOS

The only accepted translation consists of one glyph. The base assigns 11/20 to the
correct step at both forced prefixes. Retrieved neighbors are the empty string (weight
3/5) and the one-glyph string (weight 2/5). At the empty prefix both vote; after the
glyph only the second votes. The smoothed writer improves mean log loss on the complete
target, including EOS, while choosing EOS immediately in free generation. -/

namespace Counterexample

@[local simp] private theorem glyph_ne_eos (u : Unit) : some u ≠ none := by intro h; cases h

@[local simp] private theorem eos_ne_glyph (u : Unit) : none ≠ some u := (glyph_ne_eos u).symm

noncomputable def base (p : List Unit) (g : Option Unit) : ℝ :=
  if g = (if p = [] then some () else none) then 11 / 20 else 9 / 20

noncomputable def ballots (p : List Unit) : Votes Bool Unit where
  paint r := if r && p.isEmpty then some () else none
  weight r := if r then (if p = [] ∨ p = [()] then 2 / 5 else 0)
              else if p = [] then 3 / 5 else 0
  nonneg r := by cases r <;> simp <;> split_ifs <;> norm_num

noncomputable def mixed (p : List Unit) := score (ballots p) (base p) 1

/-- Mean teacher-forced negative log likelihood of the one glyph followed by EOS. -/
noncomputable def loss (q : List Unit → Option Unit → ℝ) : ℝ :=
  -(Real.log (q [] (some ())) + Real.log (q [()] none)) / 2

private theorem mix_at_root (g : Option Unit) :
    mixed [] g = if g = some () then 19 / 40 else 21 / 40 := by
  cases g with
  | none => norm_num [mixed, score, vote, total, Free.pooled, Finset.sum_filter,
      Fintype.sum_bool, ballots, base]
  | some u => cases u; norm_num [mixed, score, vote, total, Free.pooled, Finset.sum_filter,
      Fintype.sum_bool, ballots, base]

private theorem mix_at_end : mixed [()] none = 19 / 28 := by
  norm_num [mixed, score, vote, total, Free.pooled, Finset.sum_filter, Fintype.sum_bool, ballots, base]

/-- With valid laws at every prefix, even a strict improvement in mean forced loss can
turn a correct greedy translation into an unsupported empty one. -/
theorem lower_loss_stops_early :
    (∀ p, (∀ g, 0 ≤ base p g) ∧ ∑ g, base p g = 1) ∧
    (∀ p, (∀ g, 0 ≤ mixed p g) ∧ ∑ g, mixed p g = 1) ∧
    (base [] (some ()) + base [()] none) / 2 < (mixed [] (some ()) + mixed [()] none) / 2 ∧
    loss mixed < loss base ∧
    (∀ ch : List Unit → Option Unit, (∀ p g, base p g ≤ base p (ch p)) →
      stopped ch [] 1 = some [()]) ∧
    (∀ ch : List Unit → Option Unit, (∀ p g, mixed p g ≤ mixed p (ch p)) →
      stopped ch [] 1 = some []) := by
  have law (p : List Unit) : (∀ g, 0 ≤ base p g) ∧ ∑ g, base p g = 1 := by
    constructor
    · intro g; unfold base; split_ifs <;> norm_num
    · by_cases h : p = [] <;> norm_num [Fintype.sum_option, base, h]
  refine ⟨law, fun p => ⟨score_nonneg _ _ (law p).1 (by norm_num),
    score_sum _ _ (law p).2 (by norm_num)⟩, ?_, ?_, ?_, ?_⟩
  · norm_num [mix_at_root, mix_at_end, base]
  · have h := Real.log_lt_log (x := (11/20 : ℝ) * (11/20)) (y := 19/40 * (19/28))
      (by norm_num) (by norm_num)
    rw [Real.log_mul (by norm_num) (by norm_num), Real.log_mul (by norm_num) (by norm_num)] at h
    simp only [loss, mix_at_root, if_pos rfl, mix_at_end]
    norm_num [base]; linarith
  · intro ch hc
    have hroot : ch [] = some () := by
      have h := hc [] (some ())
      cases e : ch [] with
      | none => norm_num [e, base] at h
      | some u => cases u; rfl
    have hend : ch [()] = none := by
      have h := hc [()] none
      cases e : ch [()] with
      | none => rfl
      | some u => cases u; norm_num [e, base] at h
    simp [stopped, hroot, hend]
  · intro ch hc
    have h := hc [] none
    have hroot : ch [] = none := by
      cases e : ch [] with
      | none => rfl
      | some u => cases u; norm_num [e, mix_at_root] at h
    simp [stopped, hroot]

end Counterexample

end IlmTheory.RetrievedTranslation
