import Mathlib.Data.Fintype.Card

/-!
# A printable section of a finite drawing bank

The rank stream contains one digit per cell with more than one possible
name. The catalogue, singleton inverse and images are given separately.
A short code never assigns a scalar to an unnamed lifted picture.
-/

namespace IlmTheory.PrintCode

def capacity : List Nat → Nat
  | [] => 1
  | m :: ms => m * capacity ms

def legal : List Nat → List Nat → Prop
  | [], [] => True
  | m :: ms, d :: ds => d < m ∧ legal ms ds
  | _, _ => False

def rank : List Nat → List Nat → Nat
  | m :: ms, d :: ds => d + m * rank ms ds
  | _, _ => 0

def digits : List Nat → Nat → List Nat
  | [], _ => []
  | m :: ms, n => n % m :: digits ms (n / m)

theorem roundtrip (ms ds : List Nat) (h : legal ms ds) :
    digits ms (rank ms ds) = ds := by
  induction ms generalizing ds with
  | nil =>
    cases ds
    · rfl
    · exact False.elim h
  | cons m ms ih =>
    cases ds with
    | nil => exact False.elim h
    | cons d ds =>
      change d < m ∧ legal ms ds at h
      have hm := Nat.lt_of_le_of_lt (Nat.zero_le d) h.1
      rw [rank, digits, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h.1,
          Nat.add_mul_div_left _ _ hm, Nat.div_eq_of_lt h.1, Nat.zero_add, ih ds h.2]


theorem different_names (ms xs ys : List Nat) (hx : legal ms xs) (hy : legal ms ys)
    (same : rank ms xs = rank ms ys) : xs = ys := by
  rw [← roundtrip ms xs hx, same, roundtrip ms ys hy]

theorem fits (ms ds : List Nat) (h : legal ms ds) : rank ms ds < capacity ms := by
  induction ms generalizing ds with
  | nil =>
    cases ds
    · exact Nat.zero_lt_one
    · exact False.elim h
  | cons m ms ih =>
    cases ds with
    | nil => exact False.elim h
    | cons d ds =>
      change d < m ∧ legal ms ds at h
      have hm := Nat.lt_of_le_of_lt (Nat.zero_le d) h.1
      rw [rank, capacity, Nat.mul_comm m (capacity ms), ← Nat.div_lt_iff_lt_mul hm,
          Nat.add_mul_div_left _ _ hm, Nat.div_eq_of_lt h.1, Nat.zero_add]
      exact ih ds h.2

theorem all_ordinals (ms : List Nat) (n : Nat) (h : n < capacity ms) :
    legal ms (digits ms n) ∧ rank ms (digits ms n) = n := by
  induction ms generalizing n with
  | nil =>
    have hz : n = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ h)
    exact ⟨True.intro, hz.symm⟩
  | cons m ms ih =>
    rw [capacity] at h
    have hm : 0 < m := by
      cases m with
      | zero => rw [Nat.zero_mul] at h; exact False.elim (Nat.not_lt_zero n h)
      | succ m => exact Nat.zero_lt_succ _
    rw [Nat.mul_comm, ← Nat.div_lt_iff_lt_mul hm] at h
    have pair := ih _ h
    rw [digits, legal, rank, pair.2, Nat.mod_add_div]
    exact ⟨⟨Nat.mod_lt n hm,pair.1⟩,rfl⟩


/-- A lossless code on all legal choices must have one output per rank. -/
theorem no_shorter (ms : List Nat) (b : Nat) (enc : List Nat → Fin (2^b))
    (recover : Fin (2^b) → List Nat)
    (ok : ∀ ds, legal ms ds → recover (enc ds) = ds) :
    capacity ms ≤ 2^b := by
  let f : Fin (capacity ms) → Fin (2^b) := fun x => enc (digits ms x.val)
  have inj : Function.Injective f := by
    intro x y heq
    have hx := all_ordinals ms x.val x.isLt
    have hy := all_ordinals ms y.val y.isLt
    have hxy := congrArg recover heq
    change recover (enc (digits ms x.val)) = recover (enc (digits ms y.val)) at hxy
    rw [ok _ hx.1, ok _ hy.1] at hxy
    exact Fin.ext (hx.2.symm.trans ((congrArg (rank ms) hxy).trans hy.2))
  have hh := Fintype.card_le_of_injective f inj
  rw [Fintype.card_fin,Fintype.card_fin] at hh
  exact hh

theorem ordinal_width : 2^218 < (2^207*3^6*4 : Nat) ∧ (2^207*3^6*4 : Nat) ≤ 2^219 := by
  decide

theorem printable_lower (ms : List Nat) (matched : capacity ms = 2^207*3^6*4)
    (b : Nat) (enc : List Nat → Fin (2^b)) (recover : Fin (2^b) → List Nat)
    (ok : ∀ ds, legal ms ds → recover (enc ds) = ds) : 219 ≤ b := by
  have bound := no_shorter ms b enc recover ok
  rw [matched] at bound
  by_contra small
  have smaller : b ≤ 218 := Nat.le_of_lt_succ (Nat.lt_of_not_ge small)
  exact (Nat.not_lt_of_ge (bound.trans (Nat.pow_le_pow_right (by decide) smaller))) ordinal_width.1

theorem printable_upper (ms : List Nat) (matched : capacity ms = 2^207*3^6*4)
    (ds : List Nat) (h : legal ms ds) : rank ms ds < 2^219 := by
  have b := fits ms ds h
  rw [matched] at b
  exact Nat.lt_of_lt_of_le b ordinal_width.2


/-- Preserve an ordinary name if it prints the mark. Replace it by
any lawful section on all remaining drawings. -/
def restrict {C G : Type} [DecidableEq G] (print : C → G) (raw sectionName : G → C)
    (g : G) : C :=
  if print (raw g) = g then raw g else sectionName g

theorem lawful {C G : Type} [DecidableEq G] (print : C → G) (raw sectionName : G → C)
    (g : G) (existsName : print (sectionName g) = g) :
    print (restrict print raw sectionName g) = g := by
  unfold restrict
  split
  · assumption
  · exact existsName

/-- A transcription success survives restriction if the target really
is a name for this drawing. No translation reference assumption is made. -/
theorem retain_correct {C G : Type} [DecidableEq G] (print : C → G)
    (raw sectionName : G → C) (c : C) (success : raw (print c) = c) :
    restrict print raw sectionName (print c) = c := by
  have h := congrArg print success
  exact (if_pos h).trans success

theorem lawful_best {C G R : Type} [LE R] [DecidableEq G] (print : C → G)
    (raw sectionName : G → C) (score : C → R)
    (g : G) (all : ∀ c, score c ≤ score (raw g))
    (best : ∀ c, print c = g → score c ≤ score (sectionName g))
    (c : C) (hc : print c = g) : score c ≤ score (restrict print raw sectionName g) := by
  unfold restrict
  split
  · exact all c
  · exact best c hc

end IlmTheory.PrintCode
