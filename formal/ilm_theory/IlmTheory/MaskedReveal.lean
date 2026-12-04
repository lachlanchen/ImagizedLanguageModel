import Mathlib.Probability.ProbabilityMassFunction.Constructions
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Tactic

/-! # A countable law on filled word-image canvases

At a node with n empty slots their labels are their ranks in the remaining
left-to-right order. The policy chooses one such rank before observing its
word. The branch after a draw can depend on all earlier revealed words.
-/

namespace IlmTheory.MaskedReveal

open scoped ENNReal

/-- A deterministic slot policy with a normalized word law at its selected slot.
In particular the policy may maximize current modal confidence, breaking ties
leftmost, or always select the leftmost empty slot. -/
def Plan (A : Type) : ℕ → Type _
  | 0 => Unit
  | n+1 => Fin (n+1) × PMF A × (A → Plan A n)

noncomputable def sample {A : Type} : (n : ℕ) → Plan A n → PMF (Fin n → A)
  | 0, _ => PMF.pure Fin.elim0
  | n+1, (i,q,child) => q.bind (fun a =>
      (sample n (child a)).map (fun xs => Fin.insertNth (α := fun _ => A) i a xs))

/-- Clamp the word at the selected position, reveal it, and remove precisely
that coordinate before recursing. No other hidden word can affect the choice. -/
noncomputable def clamped {A : Type} : (n : ℕ) → Plan A n → (Fin n → A) → ℝ≥0∞
  | 0, _, _ => 1
  | n+1, (i,q,child), y =>
    q (y i) * clamped n (child (y i)) (Fin.removeNth (α := fun _ => A) i y)

/-- Paint a list of temporal word draws into their selected physical positions. -/
def paint {A : Type} : (n : ℕ) → Plan A n → (Fin n → A) → (Fin n → A)
  | 0, _, xs => xs
  | n+1, (i,_,child), xs =>
    Fin.insertNth (α := fun _ => A) i (xs 0) (paint n (child (xs 0)) (Fin.tail xs))

def teacherDraws {A : Type} : (n : ℕ) → Plan A n → (Fin n → A) → (Fin n → A)
  | 0, _, y => y
  | n+1, (i,_,child), y => Fin.cons (y i)
      (teacherDraws n (child (y i)) (Fin.removeNth (α := fun _ => A) i y))

theorem paint_teacher {A : Type} (n : ℕ) (plan : Plan A n) (y : Fin n → A) :
    paint n plan (teacherDraws n plan y) = y := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨i,_,child⟩ := plan
    simp [paint,teacherDraws,Fin.tail_cons,ih,Fin.insertNth_self_removeNth]

theorem teacher_paint {A : Type} (n : ℕ) (plan : Plan A n) (xs : Fin n → A) :
    teacherDraws n plan (paint n plan xs) = xs := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨i,_,child⟩ := plan
    simp [paint,teacherDraws,ih,Fin.cons_self_tail]

theorem unique_reveal_history {A : Type} (n : ℕ) (plan : Plan A n) (xs y : Fin n → A) :
    paint n plan xs = y ↔ xs = teacherDraws n plan y := by
  constructor
  · rintro rfl
    exact (teacher_paint n plan xs).symm
  · rintro rfl
    exact paint_teacher n plan y

private theorem insert_mass {A : Type} [DecidableEq A] {n : ℕ} (p : PMF (Fin n → A))
    (i : Fin (n+1)) (a : A) (y : Fin (n+1) → A) :
    (p.map (fun xs => Fin.insertNth (α := fun _ => A) i a xs)) y =
      if y i = a then p (Fin.removeNth (α := fun _ => A) i y) else 0 := by
  classical
  rw [PMF.map_apply]
  simp_rw [Fin.eq_insertNth_iff]
  by_cases h : y i = a
  · rw [tsum_eq_single (Fin.removeNth (α := fun _ => A) i y)]
    · simp [h]
    · intro x hx
      simp [h,Ne.symm hx]
  · simp [h]

/-- The sampler's point probability equals the product on the unique reveal
path compatible with the target, for any word alphabet admitting a PMF. -/
theorem exact_clamped_path {A : Type} (n : ℕ) (plan : Plan A n) (y : Fin n → A) :
    sample n plan y = clamped n plan y := by
  classical
  induction n with
  | zero =>
    have eq : y = Fin.elim0 := Subsingleton.elim _ _
    simp [sample,clamped,PMF.pure_apply,eq]
  | succ n ih =>
    obtain ⟨i,q,child⟩ := plan
    simp only [sample, PMF.bind_apply, insert_mass, clamped]
    rw [tsum_eq_single (y i)]
    · simp [ih]
    · intro a ne
      simp [Ne.symm ne]

theorem normalized_canvases {A : Type} (n : ℕ) (plan : Plan A n) :
    ∑' y, clamped n plan y = 1 := by
  simp_rw [← exact_clamped_path]
  exact (sample n plan).tsum_coe

/-- A pictured length labels a disjoint set of canvases. Index zero means
one word, up to length 47. All mass, including that of open-vocabulary words,
is counted by this normalization. -/
theorem normalized_length_and_words {A : Type} (length : PMF (Fin 47))
    (plans : ∀ i : Fin 47, Plan A (i.val+1)) :
    ∑' i : Fin 47, ∑' y, length i * clamped (i.val+1) (plans i) y = 1 := by
  simp_rw [ENNReal.tsum_mul_left, normalized_canvases, mul_one]
  exact length.tsum_coe

/-- Drawing a length first gives an actual distribution on length-tagged
complete canvases. An incompatible length contributes zero to a given point. -/
noncomputable def joint {A : Type} (length : PMF (Fin 47))
    (plans : ∀ i : Fin 47, Plan A (i.val+1)) :
    PMF (Σ i : Fin 47, Fin (i.val+1) → A) :=
  length.bind fun i => (sample _ (plans i)).map (Sigma.mk i)

theorem joint_target_mass {A : Type} (length : PMF (Fin 47))
    (plans : ∀ i : Fin 47, Plan A (i.val+1)) (l : Fin 47) (y : Fin (l.val+1) → A) :
    joint length plans ⟨l,y⟩ = length l * clamped _ (plans l) y := by
  classical
  rw [joint,PMF.bind_apply,tsum_eq_single l]
  · rw [PMF.map_apply, tsum_eq_single y]
    · simp [exact_clamped_path]
    · intro x ne
      simp [Ne.symm ne]
  · intro k ne
    rw [PMF.map_apply]
    have h (x : Fin (k.val+1) → A) : (Sigma.mk l y : Σ i : Fin 47, Fin (i.val+1) → A) ≠ ⟨k,x⟩ :=
      fun eq => ne (congrArg Sigma.fst eq).symm
    simp [h]

/-- Two positions and two words suffice. The first slot's strict modal draw
has probability 3/5. Its child also favors its first word with probability
3/5. In the other branch the best completion has probability 19/20. -/
theorem local_modes_can_miss :
    let first : Bool → ℚ := fun a => if a then 3/5 else 2/5
    let second : Bool → Bool → ℚ := fun a b =>
      if a then (if b then 3/5 else 2/5) else (if b then 1/20 else 19/20)
    first true + first false = 1 ∧
    (∀ a, second a true + second a false = 1) ∧
    first false < first true ∧ second true false < second true true ∧
    first true * second true true < first false * second false false := by
  dsimp
  norm_num

end IlmTheory.MaskedReveal
