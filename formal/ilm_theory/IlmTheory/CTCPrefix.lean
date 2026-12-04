import Mathlib

/-! # Exact mass left undecided by a finite optical spelling list

Natural weights represent the exact common-denominator numerators of binary
floating-point frame weights. All decisions share the same positive terminal
denominator. The alphabet is generic; WordStrip uses twenty-six letters.
-/

namespace IlmTheory.CTCPrefix

variable {α : Type} [DecidableEq α]

/-- Collapsed surface so far and preceding raw symbol. A blank resets repetition. -/
def advance (s : List α × Option α) : Option α → List α × Option α
  | none => (s.1, none)
  | some c => (if s.2 = some c then s.1 else s.1 ++ [c], some c)

theorem repeat_with_and_without_blank (s : List α × Option α) (c : α) :
    advance (advance s (some c)) (some c) = advance s (some c) ∧
    (advance (advance (advance s (some c)) none) (some c)).1 =
      (advance s (some c)).1 ++ [c] := by simp [advance]

private theorem prefix_step (s : List α × Option α) (c : Option α) :
    List.IsPrefix s.1 (advance s c).1 := by
  cases c with
  | none => exact List.prefix_refl _
  | some a => simp [advance]; split_ifs <;> simp

theorem prefix_never_retracted (frames : List (Option α)) (s : List α × Option α) :
    List.IsPrefix s.1 (frames.foldl advance s).1 := by
  induction frames generalizing s with
  | nil => exact List.prefix_refl _
  | cons a rest ih => exact (prefix_step s a).trans (ih (advance s a))

/-- Restrict a single path to the prefix trie for an exact terminal word. -/
def restrictWord (word : List α) (s : List α × Option α) : List (Option α) → Bool
  | [] => decide (s.1 = word)
  | a :: rest =>
    if List.IsPrefix s.1 word then restrictWord word (advance s a) rest else false

theorem restriction_is_exact (word : List α) (frames : List (Option α)) (s : List α × Option α) :
    restrictWord word s frames = decide ((frames.foldl advance s).1 = word) := by
  induction frames generalizing s with
  | nil => rfl
  | cons a rest ih =>
    simp only [restrictWord, List.foldl_cons]
    split_ifs with hp
    · exact ih _
    · have hn : (rest.foldl advance (advance s a)).1 ≠ word := by
        intro heq
        apply hp
        rw [← heq]
        exact (prefix_step s a).trans (prefix_never_retracted rest _)
      simp [hn]

/-- At one frame, all current surviving mass branches with row sum Z. Only the
newly removed mass moves into the first-discard ledger. -/
theorem discard_step (kept lost Z next fresh : Nat) (partition : next + fresh = kept*Z) :
    next + (lost*Z + fresh) = (kept+lost)*Z := by
  rw [Nat.add_mul, ← partition]
  omega

def rowProduct : List (Nat × Nat) → Nat
  | [] => 1
  | (z,_) :: rest => z * rowProduct rest

def firstDropMass : List (Nat × Nat) → Nat
  | [] => 0
  | (_,d) :: rest => d * rowProduct rest + firstDropMass rest

/-- Each first-discard stratum carries exactly the mass of all its continuations.
This identity also handles time-varying row denominators. -/
theorem propagated_discard_mass (rows : List (Nat × Nat)) (lost : Nat) :
    rows.foldl (fun x p => x*p.1+p.2) lost = lost*rowProduct rows + firstDropMass rows := by
  induction rows generalizing lost with
  | nil => simp [rowProduct, firstDropMass]
  | cons a rest ih =>
    rcases a with ⟨z, d⟩
    simp only [List.foldl_cons, rowProduct, firstDropMass]
    rw [ih]
    ring

/-- Different complete spellings are disjoint CTC events. Their downstream
pair can agree, including a common abstention. -/
def groupMass {S G : Type*} [DecidableEq G] (s : Finset S) (weight : S → Nat)
    (classify : S → G) (g : G) : Nat :=
  ∑ i ∈ s, if classify i = g then weight i else 0

theorem group_interval {S G : Type*} [DecidableEq S] [DecidableEq G]
    (known rest : Finset S) (disj : Disjoint known rest) (weight : S → Nat)
    (classify : S → G) (g : G) :
    groupMass known weight classify g ≤ groupMass (known ∪ rest) weight classify g ∧
    groupMass (known ∪ rest) weight classify g ≤ groupMass known weight classify g + ∑ s ∈ rest, weight s := by
  unfold groupMass
  rw [Finset.sum_union disj]
  constructor
  · omega
  · apply Nat.add_le_add_left
    exact Finset.sum_le_sum fun i _ => by split_ifs <;> simp

theorem strict_group_winner {S G : Type*} [DecidableEq S] [DecidableEq G]
    (known rest : Finset S) (disj : Disjoint known rest) (weight : S → Nat)
    (classify : S → G) (winner : G)
    (margin : ∀ g ≠ winner, groupMass known weight classify g + ∑ s ∈ rest, weight s <
      groupMass known weight classify winner) :
    ∀ g ≠ winner, groupMass (known ∪ rest) weight classify g <
      groupMass (known ∪ rest) weight classify winner := by
  intro g h
  exact lt_of_le_of_lt (group_interval known rest disj weight classify g).2
    (lt_of_lt_of_le (margin g h) (group_interval known rest disj weight classify winner).1)

/-- A nominated spelling holding strictly more than half the full mass is the
unique spelling winner and its deterministic analysis (even abstention) wins
over every other group. It stays first inside its own group, so its complete
record is the one selected after any additional nominations. -/
theorem majority_spelling_and_analysis {S G : Type*} [DecidableEq S] [DecidableEq G]
    (s : S) (rest : Finset S) (fresh : s ∉ rest) (p : S → Nat) (classify : S → G)
    (majority : ∑ x ∈ insert s rest, p x < 2 * p s) :
    (∀ t ∈ insert s rest, t ≠ s → p t < p s) ∧
    ∀ g ≠ classify s, groupMass (insert s rest) p classify g <
      groupMass (insert s rest) p classify (classify s) := by
  rw [Finset.sum_insert fresh] at majority
  have gap : ∑ x ∈ rest, p x < p s := by omega
  constructor
  · intro t ht ne
    have mem := (Finset.mem_insert.mp ht).resolve_left ne
    exact lt_of_le_of_lt (Finset.single_le_sum (f := p) (fun i _ => Nat.zero_le (p i)) mem) gap
  · have disj : Disjoint ({s} : Finset S) rest := by simpa
    have win := strict_group_winner {s} rest disj p classify (classify s) (by
      intro g ne
      simpa [groupMass, Ne.symm ne] using gap)
    simpa using win

end IlmTheory.CTCPrefix
