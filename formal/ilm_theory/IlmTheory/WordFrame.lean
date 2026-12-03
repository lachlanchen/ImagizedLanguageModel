import Mathlib.Data.Finset.Prod
import Mathlib.Data.Finset.Card
import Mathlib.Data.List.Basic

/-!
# Exact capacity of a word-and-frame writer

A word and a pair of surrounding strips specify an emitted list of ink tiles.
Addresses are zero-based, half-open intervals. Inventories contain distinct
surfaces, as in the frozen planner's word and frame dictionaries.
-/

namespace IlmTheory.WordFrame

variable {α : Type*}

abbrev Frame (α : Type*) := List α × List α
abbrev Address := ℕ × ℕ

def paint (word : List α) (frame : Frame α) : List α :=
  frame.1 ++ word ++ frame.2

def wordAt (target : List α) (a : Address) : List α :=
  (target.drop a.1).take (a.2 - a.1)

def frameAt (target : List α) (a : Address) : Frame α :=
  (target.take a.1, target.drop a.2)

/-- Every admissible address survives, even when another address spells the same word. -/
def witnesses [DecidableEq α] (words : Finset (List α)) (frames : Finset (Frame α))
    (target : List α) : Finset Address :=
  ((Finset.range target.length) ×ˢ Finset.range (target.length + 1)).filter fun a =>
    a.1 < a.2 ∧ wordAt target a ∈ words ∧ frameAt target a ∈ frames

theorem mem_witnesses_iff [DecidableEq α] {W : Finset (List α)} {F : Finset (Frame α)}
    {t : List α} {a : Address} :
    a ∈ witnesses W F t ↔ a.1 < a.2 ∧ a.2 ≤ t.length ∧
      wordAt t a ∈ W ∧ frameAt t a ∈ F := by
  simp only [witnesses, Finset.mem_filter, Finset.mem_product, Finset.mem_range,
    Nat.lt_succ_iff]
  constructor
  · rintro ⟨⟨_, hend⟩, hlt, hw, hf⟩
    exact ⟨hlt, hend, hw, hf⟩
  · rintro ⟨hlt, hend, hw, hf⟩
    exact ⟨⟨lt_of_lt_of_le hlt hend, hend⟩, hlt, hw, hf⟩

/-- Reassemble the prefix, the addressed tiles and the suffix. -/
theorem replay_interval (t : List α) (a : Address) (h : a.1 ≤ a.2) :
    paint (wordAt t a) (frameAt t a) = t := by
  have hd : (t.drop a.1).drop (a.2 - a.1) = t.drop a.2 := by
    rw [List.drop_drop, Nat.sub_add_cancel h]
  simp only [paint, wordAt, frameAt, List.append_assoc]
  rw [← hd, List.take_append_drop, List.take_append_drop]

/-- Reading a painted word at its construction address recovers both native surfaces. -/
theorem read_painted (w : List α) (f : Frame α) :
    let a : Address := (f.1.length, f.1.length + w.length)
    wordAt (paint w f) a = w ∧ frameAt (paint w f) a = f := by
  obtain ⟨p, s⟩ := f
  dsimp [paint, wordAt, frameAt]
  constructor
  · simp [List.append_assoc, List.drop_left, List.take_left]
  · rw [← List.length_append, List.drop_left, List.append_assoc, List.take_left]

variable [DecidableEq α]

/-- A trained word/frame pair paints the target exactly iff the scanner records
an address with that word and those two ends. This holds for each pair separately. -/
theorem construction_iff {W : Finset (List α)} {F : Finset (Frame α)}
    {w t : List α} {f : Frame α} (hne : w ≠ []) :
    (w ∈ W ∧ f ∈ F ∧ paint w f = t) ↔
    ∃ a ∈ witnesses W F t, wordAt t a = w ∧ frameAt t a = f := by
  constructor
  · rintro ⟨hw, hf, rfl⟩
    let a : Address := (f.1.length, f.1.length + w.length)
    obtain ⟨ha, hb⟩ := read_painted w f
    refine ⟨a, mem_witnesses_iff.mpr ⟨?_, ?_, ?_, ?_⟩, ha, hb⟩
    · have hp : 0 < w.length := List.length_pos.mpr hne
      exact Nat.lt_add_of_pos_right hp
    · simp [a, paint]
    · change wordAt (paint w f) (f.1.length, f.1.length + w.length) ∈ W
      rw [ha]
      exact hw
    · change frameAt (paint w f) (f.1.length, f.1.length + w.length) ∈ F
      rw [hb]
      exact hf
  · rintro ⟨a, hm, hw, hf⟩
    obtain ⟨hlt, _, hw', hf'⟩ := mem_witnesses_iff.mp hm
    exact ⟨hw ▸ hw', hf ▸ hf', hw ▸ hf ▸ replay_interval t a hlt.le⟩

/-- Only one address can account for a specified word and its full frame. -/
theorem witness_endpoints {W : Finset (List α)} {F : Finset (Frame α)}
    {t : List α} {a : Address} (h : a ∈ witnesses W F t) :
    a = ((frameAt t a).1.length, (frameAt t a).1.length + (wordAt t a).length) := by
  obtain ⟨hlt, hend, _, _⟩ := mem_witnesses_iff.mp h
  have hi := le_trans hlt.le hend
  have hs : a.2 - a.1 ≤ t.length - a.1 := Nat.sub_le_sub_right hend _
  simp [frameAt, wordAt, List.length_take, List.length_drop, Nat.min_eq_left hi,
    Nat.min_eq_left hs, Nat.add_sub_of_le hlt.le]

/-- For a fixed trained anchor, exact recovery by some trained frame is equivalent
to finding its word surface at any one of the target's surviving addresses. -/
theorem fixed_anchor_iff {W : Finset (List α)} {F : Finset (Frame α)}
    {w t : List α} (hw : w ∈ W) (hne : w ≠ []) :
    (∃ f ∈ F, paint w f = t) ↔ ∃ a ∈ witnesses W F t, wordAt t a = w := by
  constructor
  · rintro ⟨f, hf, h⟩
    obtain ⟨a, hm, he, _⟩ := (construction_iff hne).mp ⟨hw, hf, h⟩
    exact ⟨a, hm, he⟩
  · rintro ⟨a, hm, he⟩
    obtain ⟨hlt, _, _, hf⟩ := mem_witnesses_iff.mp hm
    exact ⟨frameAt t a, hf, he ▸ replay_interval t a hlt.le⟩

/-- The full word-and-frame ceiling accepts precisely the targets the scanner hits. -/
theorem expressible_iff {W : Finset (List α)} {F : Finset (Frame α)}
    (hne : ∀ w ∈ W, w ≠ []) (t : List α) :
    (∃ w ∈ W, ∃ f ∈ F, paint w f = t) ↔ (witnesses W F t).Nonempty := by
  constructor
  · rintro ⟨w, hw, f, hf, h⟩
    obtain ⟨a, hm, _⟩ := (fixed_anchor_iff hw (hne w hw)).mp ⟨f, hf, h⟩
    exact ⟨a, hm⟩
  · rintro ⟨a, hm⟩
    obtain ⟨hlt, _, hw, hf⟩ := mem_witnesses_iff.mp hm
    exact ⟨_, hw, _, hf, replay_interval t a hlt.le⟩

/-- Count rows by their distinct indices, so repeated target surfaces remain separate.
The frozen output's exact count is bounded by the selected-anchor ceiling, which
is bounded in turn by unrestricted expressibility. -/
theorem panel_ceilings {ι : Type*} (rows : Finset ι)
    (W : Finset (List α)) (F : Finset (Frame α))
    (target word : ι → List α) (frame : ι → Frame α)
    (hw : ∀ i ∈ rows, word i ∈ W) (hf : ∀ i ∈ rows, frame i ∈ F)
    (hne : ∀ w ∈ W, w ≠ []) :
    let exactRows := rows.filter fun i => paint (word i) (frame i) = target i
    let fixedRows := rows.filter fun i =>
      ((witnesses W F (target i)).filter fun a => wordAt (target i) a = word i).Nonempty
    let anyRows := rows.filter fun i => (witnesses W F (target i)).Nonempty
    exactRows.card ≤ fixedRows.card ∧ fixedRows.card ≤ anyRows.card := by
  constructor
  · apply Finset.card_le_card
    intro i hi
    obtain ⟨hr, he⟩ := Finset.mem_filter.mp hi
    have hwi := hw i hr
    obtain ⟨a, hm, ha⟩ := (fixed_anchor_iff hwi (hne _ hwi)).mp ⟨frame i, hf i hr, he⟩
    exact Finset.mem_filter.mpr ⟨hr, a, Finset.mem_filter.mpr ⟨hm, ha⟩⟩
  · apply Finset.card_le_card
    intro i hi
    obtain ⟨hr, a, ha⟩ := Finset.mem_filter.mp hi
    exact Finset.mem_filter.mpr ⟨hr, a, (Finset.mem_filter.mp ha).1⟩

/-- Repeated tiles can produce two witnesses with the same anchor and different frames. -/
theorem repeated_tile_has_two_addresses :
    let W : Finset (List ℕ) := {[0]}
    let F : Finset (Frame ℕ) := {([], [0]), ([0], [])}
    (0, 1) ∈ witnesses W F [0, 0] ∧ (1, 2) ∈ witnesses W F [0, 0] := by
  decide

end IlmTheory.WordFrame
