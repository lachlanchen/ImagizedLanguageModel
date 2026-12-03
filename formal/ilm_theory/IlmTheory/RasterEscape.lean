import Mathlib

/-!
# Greedy decoding with a normalized spatial escape law

A raster has exactly `n` bytes in scan order. Its conditional byte law can depend on
the entire prefix. Zero denotes background. Blank and every trained tile are excluded
from the escape support. The language-level symbols (trained tiles and EOS) have an
arbitrary normalized distribution at each history.
-/
namespace IlmTheory.RasterEscape

open scoped NNReal BigOperators

abbrev Byte := Fin 256

structure ByteLaw where
  next : List Byte → Byte → ℝ≥0
  total : ∀ p, ∑ b, next p b = 1

theorem byte_le_one (q : ByteLaw) (p : List Byte) (b : Byte) : q.next p b ≤ 1 := by
  rw [← q.total p]
  exact Finset.single_le_sum (fun i _ => zero_le (q.next p i)) (Finset.mem_univ b)

noncomputable def mass (q : ByteLaw) (p : List Byte) : List Byte → ℝ≥0
  | [] => 1
  | b :: s => q.next p b * mass q (p ++ [b]) s

theorem mass_le_one (q : ByteLaw) (p s : List Byte) : mass q p s ≤ 1 := by
  induction s generalizing p with
  | nil => simp [mass]
  | cons b s ih =>
    simpa [mass] using mul_le_mul' (byte_le_one q p b) (ih (p ++ [b]))

theorem mass_append (q : ByteLaw) (p u v : List Byte) :
    mass q p (u ++ v) = mass q p u * mass q (p ++ u) v := by
  induction u generalizing p with
  | nil => simp [mass]
  | cons b u ih => simp [mass, ih, List.append_assoc, mul_assoc]

theorem path_le_prefix (q : ByteLaw) (p u v : List Byte) :
    mass q p (u ++ v) ≤ mass q p u := by
  rw [mass_append]
  simpa using mul_le_mul_left' (mass_le_one q (p ++ u) v) (mass q p u)

private theorem zero_or_first (s : List Byte) :
    s = List.replicate s.length 0 ∨
      ∃ (k : ℕ) (b : Byte) (t : List Byte), b ≠ 0 ∧ s = List.replicate k 0 ++ b :: t := by
  induction s with
  | nil => exact Or.inl rfl
  | cons b s ih =>
    by_cases hb : b = 0
    · subst b
      rcases ih with h | ⟨k, b, t, hb, h⟩
      · left
        simpa [List.replicate_succ] using congrArg (List.cons (0 : Byte)) h
      · right
        exact ⟨k+1,b,t,hb,by simpa [List.replicate_succ] using congrArg (List.cons (0 : Byte)) h⟩
    · exact Or.inr ⟨0,b,s,hb,rfl⟩

noncomputable def firstBound (q : ByteLaw) (n : ℕ) : ℝ≥0 :=
  (Finset.range n).sup fun k =>
    mass q [] (List.replicate k 0) *
      (Finset.univ.erase (0 : Byte)).sup (q.next (List.replicate k 0))

theorem nonblank_mass_le_bound (q : ByteLaw) (s : List Byte)
    (hs : s ≠ List.replicate s.length 0) : mass q [] s ≤ firstBound q s.length := by
  obtain ⟨k,b,t,hb,h⟩ := (zero_or_first s).resolve_left hs
  have hk : k < s.length := by simp [h]
  let p : List Byte := List.replicate k 0
  have hb' : b ∈ Finset.univ.erase (0 : Byte) := Finset.mem_erase.mpr ⟨hb,Finset.mem_univ _⟩
  calc
    mass q [] s = mass q [] ((p ++ [b]) ++ t) := by simp [h,p,List.append_assoc]
    _ ≤ mass q [] (p ++ [b]) := path_le_prefix q [] _ t
    _ = mass q [] p * q.next p b := by rw [mass_append]; simp [mass]
    _ ≤ mass q [] p * (Finset.univ.erase (0 : Byte)).sup (q.next p) :=
      mul_le_mul_left' (Finset.le_sup hb') _
    _ ≤ firstBound q s.length := Finset.le_sup (f := fun i =>
      mass q [] (List.replicate i 0) * (Finset.univ.erase (0 : Byte)).sup (q.next (List.replicate i 0))) (Finset.mem_range.mpr hk)

/-- Cartesian product of exactly n byte positions, including the unique empty raster at n = 0. -/
def Raster : ℕ → Type
  | 0 => Unit
  | n+1 => Byte × Raster n

instance rasterFintype : (n : ℕ) → Fintype (Raster n)
  | 0 => inferInstanceAs (Fintype Unit)
  | n+1 => by
    letI := rasterFintype n
    exact inferInstanceAs (Fintype (Byte × Raster n))

def bytes : (n : ℕ) → Raster n → List Byte
  | 0, _ => []
  | n+1, (b,r) => b :: bytes n r

@[simp] theorem bytes_length (n : ℕ) (r : Raster n) : (bytes n r).length = n := by
  induction n with
  | zero => rfl
  | succ n ih => obtain ⟨_,t⟩ := r; simp [bytes,ih]

theorem raster_total (q : ByteLaw) (n : ℕ) (p : List Byte) :
    ∑ r : Raster n, mass q p (bytes n r) = 1 := by
  induction n generalizing p with
  | zero => change (∑ _r : Unit, (1 : ℝ≥0)) = 1; simp
  | succ n ih =>
    change (∑ r : Byte × Raster n, q.next p r.1 * mass q (p ++ [r.1]) (bytes n r.2)) = 1
    rw [Fintype.sum_prod_type]
    simp_rw [← Finset.mul_sum, ih, mul_one]
    exact q.total p

noncomputable local instance (n : ℕ) : DecidableEq (Raster n) := Classical.decEq _

noncomputable def forbidden {n : ℕ} (trained : Finset (Raster n)) : Finset (Raster n) := by
  classical
  exact trained ∪ Finset.univ.filter fun r => bytes n r = List.replicate n 0

noncomputable def normalizer (q : ByteLaw) {n : ℕ} (trained : Finset (Raster n)) : ℝ≥0 :=
  ∑ r ∈ (forbidden trained)ᶜ, mass q [] (bytes n r)

theorem normalizer_eq (q : ByteLaw) {n : ℕ} (trained : Finset (Raster n)) :
    normalizer q trained = 1 - ∑ r ∈ forbidden trained, mass q [] (bytes n r) := by
  classical
  have h := Finset.sum_compl_add_sum (forbidden trained) (fun r => mass q [] (bytes n r))
  rw [raster_total] at h
  unfold normalizer
  rw [← h, add_tsub_cancel_right]

theorem escape_total (q : ByteLaw) {n : ℕ} (trained : Finset (Raster n))
    (hz : normalizer q trained ≠ 0) :
    ∑ r ∈ (forbidden trained)ᶜ, mass q [] (bytes n r) / normalizer q trained = 1 := by
  rw [← Finset.sum_div]
  exact div_self hz

theorem allowed_le_bound (q : ByteLaw) {n : ℕ} (trained : Finset (Raster n))
    (r : Raster n) (hr : r ∉ forbidden trained) : mass q [] (bytes n r) ≤ firstBound q n := by
  classical
  have hn : bytes n r ≠ List.replicate n 0 := by
    intro h
    exact hr (by simp [forbidden,h])
  simpa using nonblank_mass_le_bound q (bytes n r) (by simpa using hn)

theorem mixture_total {D : Type*} [Fintype D] (q : ByteLaw) {n : ℕ}
    (trained : Finset (Raster n)) (ε : ℝ≥0) (hε : ε ≤ 1)
    (hz : normalizer q trained ≠ 0) (π : D → ℝ≥0) (hπ : ∑ d, π d = 1) :
    (∑ d, (1-ε) * π d) +
      ∑ r ∈ (forbidden trained)ᶜ, ε * (mass q [] (bytes n r) / normalizer q trained) = 1 := by
  rw [← Finset.mul_sum, ← Finset.mul_sum, hπ, escape_total q trained hz, mul_one, mul_one,
    tsub_add_cancel_of_le hε]

theorem max_allowed_mass_le_bound (q : ByteLaw) {n : ℕ} (trained : Finset (Raster n)) :
    ((forbidden trained)ᶜ : Finset (Raster n)).sup (fun r => mass q [] (bytes n r)) ≤
      firstBound q n := by
  apply Finset.sup_le
  intro r hr
  exact allowed_le_bound q trained r (Finset.mem_compl.mp hr)

/-- D contains one symbol per trained tile and one for EOS. π is its conditional law
at any fixed language history; best may be any member of its original argmax set. -/
theorem greedy_certificate {D : Type*} [Fintype D] (q : ByteLaw) {n : ℕ}
    (trained : Finset (Raster n)) (ε : ℝ≥0) (hε : ε < 1) (hz : 0 < normalizer q trained)
    (π : D → ℝ≥0) (hπ : ∑ d, π d = 1) (best : D) (hbest : ∀ d, π d ≤ π best)
    (hcert : ε * firstBound q n / normalizer q trained < (1-ε) / Fintype.card D) :
    (∀ r : Raster n, r ∉ forbidden trained →
      ε * (mass q [] (bytes n r) / normalizer q trained) < (1-ε) * π best) ∧
    (∀ d, (1-ε) * π d = (1-ε) * π best ↔ π d = π best) ∧
    (∀ d, (1-ε) * π d ≤ (1-ε) * π best) := by
  have hcard : 0 < Fintype.card D := Fintype.card_pos_iff.mpr ⟨best⟩
  have hav : 1 ≤ (Fintype.card D : ℝ≥0) * π best := by
    calc
      1 = ∑ d, π d := hπ.symm
      _ ≤ ∑ _d : D, π best := Finset.sum_le_sum fun d _ => hbest d
      _ = _ := by simp [nsmul_eq_mul]
  have hscale : 0 < 1-ε := tsub_pos_of_lt hε
  refine ⟨?_,fun d => mul_right_inj' (ne_of_gt hscale),fun d => mul_le_mul_left' (hbest d) _⟩
  intro r hr
  calc
    ε * (mass q [] (bytes n r) / normalizer q trained)
        ≤ ε * firstBound q n / normalizer q trained := by
          rw [← mul_div_assoc]
          exact (div_le_div_right hz).mpr (mul_le_mul_left' (allowed_le_bound q trained r hr) ε)
    _ < (1-ε) / Fintype.card D := hcert
    _ ≤ (1-ε) * π best := by
      apply (div_le_iff₀ (by exact_mod_cast hcard : 0 < (Fintype.card D : ℝ≥0))).mpr
      calc
        1-ε = (1-ε) * 1 := (mul_one _).symm
        _ ≤ (1-ε) * ((Fintype.card D : ℝ≥0) * π best) := mul_le_mul_left' hav _
        _ = _ := by ac_rfl

/-- The discrete prior has exactly one label per trained tile, plus EOS (`none`).
All unseen rasters are strictly below each discrete maximizer; scaling preserves ties. -/
theorem seen_eos_greedy {n : ℕ} (trained : Finset (Raster n)) (q : ByteLaw)
    (ε : ℝ≥0) (hε : ε < 1) (hz : 0 < normalizer q trained)
    (π : Option (↥trained) → ℝ≥0) (hπ : ∑ d, π d = 1)
    (best : Option (↥trained)) (hbest : ∀ d, π d ≤ π best)
    (hcert : ε * firstBound q n / normalizer q trained < (1-ε) / (trained.card + 1)) :
    (∀ r : Raster n, r ∉ forbidden trained →
      ε * (mass q [] (bytes n r) / normalizer q trained) < (1-ε) * π best) ∧
    (∀ d, (1-ε) * π d = (1-ε) * π best ↔ π d = π best) ∧
    (∀ d, (1-ε) * π d ≤ (1-ε) * π best) := by
  apply greedy_certificate q trained ε hε hz π hπ best hbest
  simpa [Nat.cast_add, add_comm] using hcert

end IlmTheory.RasterEscape
