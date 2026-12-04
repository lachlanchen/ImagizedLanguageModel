import IlmTheory.RetrievedTranslation

/-!
# Source-conditioned decoding of ordered English image blocks

Blocks contain four ordered native cells. The final valid position is EOS, including
when a complete four-glyph block is followed by a fresh terminal block. Padding never
requires a score. A fixed source and BOS are implicit in the block predictor.

The feedback certificate requires the same deterministic block encoder for emitted
and reference ink. On a correct prefix this identifies the full-block context exactly.
The registered motor maps the whole joint 64-coordinate code through a 256-unit
hidden layer to four rows of 121 logits. The scores read no earlier within-block
choices. The abstract cell alphabet can be the 120 admissible native tiles, with
EOS represented by `none` and the ink cap set to 192.
-/

namespace IlmTheory.OrderedBlock

open scoped NNReal
open Finset

variable {E G : Type*}

abbrev Block (A : Type*) := Fin 4 → A

def slot (i : ℕ) : Fin 4 := ⟨i % 4, Nat.mod_lt _ (by decide)⟩

inductive Cell (G : Type*)
  | glyph (g : G) | eos | pad
  deriving DecidableEq

/-- A native reference block as presented to the joint encoder. -/
def surface (t : List G) (k : ℕ) (j : Fin 4) : Cell G :=
  let i := 4*k + j.val
  if h : i < t.length then .glyph t[i] else if i = t.length then .eos else .pad

theorem ink_cell (t : List G) (i : ℕ) (h : i < t.length) :
    surface t (i / 4) (slot i) = .glyph t[i] := by
  simp [surface, slot, Nat.div_add_mod, h]

theorem terminal_cell (t : List G) : surface t (t.length / 4) (slot t.length) = .eos := by
  simp [surface, slot, Nat.div_add_mod]

theorem padding_cell (t : List G) (k : ℕ) (j : Fin 4) (h : t.length < 4*k + j.val) :
    surface t k j = .pad := by simp [surface, h.not_lt, h.ne']

/-- Gold or feedback context for the first k *completed* blocks, in order. -/
def context (encode : Block (Cell G) → E) (t : List G) (k : ℕ) : List E :=
  (List.range k).map fun j => encode (surface t j)

/-- Re-encoding all complete visible blocks on a correct prefix gives the same
continuous history as the reference diagnostic, even with a joint nonlinear encoder. -/
theorem recoded_prefix (encode : Block (Cell G) → E) (t : List G) (i : ℕ)
    (hi : i ≤ t.length) :
    context encode (t.take i) ((t.take i).length / 4) = context encode t (i / 4) := by
  simp only [List.length_take, Nat.min_eq_left hi, context]
  apply List.map_congr_left
  intro k hk
  apply congrArg encode
  funext j
  have hk' := List.mem_range.mp hk
  have hj := j.isLt
  have hpos : 4*k + j.val < i := by omega
  have hin : 4*k + j.val < (t.take i).length := by simpa [Nat.min_eq_left hi] using hpos
  simp only [surface, dif_pos hin, dif_pos (hpos.trans_le hi), List.getElem_take']

/-- A shared linear / activation / linear motor has a declared logit variation
bound from its operator norms. Additive output biases cancel in differences. -/
theorem motor_lipschitz {U V : Type*} [SeminormedAddCommGroup U] [NormedSpace ℝ U]
    [SeminormedAddCommGroup V] [NormedSpace ℝ V] (input : U →L[ℝ] V) (bias : V)
    (act : V → V) {K : ℝ≥0} (ha : LipschitzWith K act) (row : V →L[ℝ] ℝ) (offset : ℝ) :
    LipschitzWith (‖row‖₊ * (K * ‖input‖₊)) (fun x => row (act (input x + bias)) + offset) := by
  apply LipschitzWith.of_dist_le_mul
  intro x y
  rw [dist_add_right]
  calc
    _ ≤ ‖row‖₊ * dist (act (input x + bias)) (act (input y + bias)) := row.lipschitz.dist_le_mul _ _
    _ ≤ ‖row‖₊ * (K * dist (input x + bias) (input y + bias)) :=
      mul_le_mul_of_nonneg_left (ha.dist_le_mul _ _) (by positivity)
    _ ≤ ‖row‖₊ * (K * (‖input‖₊ * dist x y)) := by
      rw [dist_add_right]
      gcongr
      exact input.lipschitz.dist_le_mul _ _
    _ = _ := by push_cast; ring

/-- A bound on two individual logits gives a bound on their difference. -/
theorem lead_of_latent_error [PseudoMetricSpace E] (motor : E → Option G → ℝ)
    (a b : Option G) (z ref : E) (ε : ℝ) (La Lb : ℝ≥0)
    (ha : LipschitzWith La (fun u => motor u a)) (hb : LipschitzWith Lb (fun u => motor u b))
    (near : dist z ref ≤ ε)
    (margin : (La + Lb : ℝ) * ε < motor ref a - motor ref b) : motor z b < motor z a := by
  have h := (ha.sub hb).dist_le_mul ref z
  rw [Real.dist_eq, dist_comm ref z, NNReal.coe_add] at h
  have h' := (le_abs_self _).trans (h.trans (mul_le_mul_of_nonneg_left near (by positivity)))
  linarith

/-- Only correct reference prefixes need a unique next choice. At the last
prefix the required choice is EOS even when no ink budget remains. -/
theorem stopped_of_reference_steps (choose : List G → Option G) (t : List G) (cap : ℕ)
    (fits : t.length ≤ cap) (steps : ∀ i ≤ t.length, choose (t.take i) = t[i]?) :
    RetrievedTranslation.stopped choose [] cap = some t := by
  have endChoice : choose t = none := by
    simpa using steps t.length le_rfl
  have run (n i : ℕ) (hi : i ≤ t.length) (room : t.length ≤ i + n) :
      RetrievedTranslation.stopped choose (t.take i) n = some t := by
    induction n generalizing i with
    | zero =>
      have he : i = t.length := by omega
      subst i
      simp [RetrievedTranslation.stopped, endChoice]
    | succ n ih =>
      by_cases he : i = t.length
      · subst i
        simp [RetrievedTranslation.stopped, endChoice]
      · have hlt : i < t.length := by omega
        have hstep := steps i hi
        rw [List.getElem?_eq_getElem hlt] at hstep
        have happ : t.take (i+1) = t.take i ++ [t[i]] := by
          rw [List.take_succ, List.getElem?_eq_getElem hlt]; rfl
        simp only [RetrievedTranslation.stopped, hstep, ← happ]
        exact ih (i+1) (by omega) (by omega)
  simpa using run cap 0 (Nat.zero_le _) (by simpa using fits)

/-- Variation of the observed logit change, measured over the entire native alphabet
and EOS. -/
noncomputable def oscillation {A : Type*} [Fintype A] [Nonempty A] (d : A → ℝ) : ℝ :=
  univ.sup' univ_nonempty d - univ.inf' univ_nonempty d

/-- The oscillation is the least uniform upper bound on change of any pairwise margin. -/
theorem oscillation_le_iff {A : Type*} [Fintype A] [Nonempty A] (d : A → ℝ) (r : ℝ) :
    oscillation d ≤ r ↔ ∀ a b, d b - d a ≤ r := by
  constructor
  · intro h a b
    exact (sub_le_sub (le_sup' d (mem_univ b)) (inf'_le d (mem_univ a))).trans h
  · intro h
    obtain ⟨a, _, ha⟩ := exists_mem_eq_inf' univ_nonempty d
    obtain ⟨b, _, hb⟩ := exists_mem_eq_sup' univ_nonempty d
    simpa [oscillation, ha, hb] using h a b

theorem oscillation_add_constant {A : Type*} [Fintype A] [Nonempty A] (d : A → ℝ) (c : ℝ) :
    oscillation (fun a => d a + c) = oscillation d := by
  apply le_antisymm
  · apply (oscillation_le_iff _ _).2
    intro a b
    simpa using (oscillation_le_iff d _).1 le_rfl a b
  · apply (oscillation_le_iff _ _).2
    intro a b
    simpa using (oscillation_le_iff (fun a => d a + c) _).1 le_rfl a b

/-- The exact condition against one rival uses the difference of its logit
change and the target's. A common shift cancels. -/
theorem transferred_lead_iff {A : Type*} (oracle actual : A → ℝ) (a b : A) :
    actual b < actual a ↔
      (actual b - oracle b) - (actual a - oracle a) < oracle a - oracle b := by
  constructor <;> intro h <;> linarith

/-- Compare oracle and predicted scores at the same slot. -/
theorem lead_of_oscillation {A : Type*} [Fintype A] [Nonempty A] (oracle actual : A → ℝ)
    (a b : A) (gap : oscillation (fun g => actual g - oracle g) < oracle a - oracle b) :
    actual b < actual a := by
  have pair := (oscillation_le_iff (fun g => actual g - oracle g) _).1 le_rfl a b
  exact (transferred_lead_iff oracle actual a b).2 (pair.trans_lt gap)

/-- The actual per-slot logits, after re-encoding each preceding complete block. -/
def logits (encode : Block (Cell G) → E) (predict : List E → E)
    (motor : E → Fin 4 → Option G → ℝ) (p : List G) :=
  motor (predict (context encode p (p.length / 4))) (slot p.length)

/-- The comparison is required only along the target, including its terminal slot. -/
private theorem stop_of_transferred (encode : Block (Cell G) → E) (predict : List E → E)
    (motor : E → Fin 4 → Option G → ℝ) (choose : List G → Option G)
    (t : List G) (cap : ℕ) (fits : t.length ≤ cap)
    (best : ∀ p b, logits encode predict motor p b ≤ logits encode predict motor p (choose p))
    (wins : ∀ i, i ≤ t.length → ∀ b, b ≠ t[i]? →
      let read := fun z => motor z (slot i)
      let z := predict (context encode t (i/4))
      read z b < read z (t[i]?)) :
    RetrievedTranslation.stopped choose [] cap = some t := by
  apply stopped_of_reference_steps choose t cap fits
  intro i hi
  by_contra bad
  have strict := wins i hi _ bad
  have highest := best (t.take i) (t[i]?)
  simp only [logits] at highest
  rw [recoded_prefix encode t i hi] at highest
  simp only [List.length_take, Nat.min_eq_left hi] at highest
  exact (not_lt_of_ge highest) strict

/-- A norm certificate for an admissible native target. Bound the error once per
block and the oracle margin separately against every competitor at every valid cell.
The Lipschitz constants apply to the output rows of the dense joint motor. -/
theorem exact_of_block_error [PseudoMetricSpace E]
    (encode : Block (Cell G) → E) (predict : List E → E)
    (motor : E → Fin 4 → Option G → ℝ) (choose : List G → Option G)
    (t : List G) (cap : ℕ) (fits : t.length ≤ cap) (ε : ℕ → ℝ)
    (L : Fin 4 → Option G → ℝ≥0)
    (best : ∀ p b, logits encode predict motor p b ≤ logits encode predict motor p (choose p))
    (near : ∀ k, 4*k ≤ t.length →
      dist (predict (context encode t k)) (encode (surface t k)) ≤ ε k)
    (lip : ∀ i, i ≤ t.length → ∀ a,
      LipschitzWith (L (slot i) a) (fun z => motor z (slot i) a))
    (margin : ∀ i, i ≤ t.length → ∀ b, b ≠ t[i]? →
      let gold := motor (encode (surface t (i/4))) (slot i)
      (L (slot i) (t[i]?) + L (slot i) b : ℝ) * ε (i/4) < gold (t[i]?) - gold b) :
    RetrievedTranslation.stopped choose [] cap = some t := by
  apply stop_of_transferred encode predict motor choose t cap fits best
  intro i hi b hb
  exact lead_of_latent_error (fun z => motor z (slot i))
    _ _ _ _ _ _ _ (lip i hi _) (lip i hi _) (near _ ((Nat.mul_div_le i 4).trans hi)) (margin i hi b hb)

/-- An empirical certificate on observed logits requires no estimated Lipschitz
constant. Only a correctly decoded prefix can be replaced by its reference context. -/
theorem exact_of_observed_oscillation [Fintype G]
    (encode : Block (Cell G) → E) (predict : List E → E)
    (motor : E → Fin 4 → Option G → ℝ) (choose : List G → Option G)
    (t : List G) (cap : ℕ) (fits : t.length ≤ cap)
    (best : ∀ p b, logits encode predict motor p b ≤ logits encode predict motor p (choose p))
    (margin : ∀ i, i ≤ t.length → ∀ b, b ≠ t[i]? →
      let read := fun z => motor z (slot i)
      let gold := read (encode (surface t (i/4)))
      let pred := read (predict (context encode t (i/4)))
      oscillation (fun a => pred a - gold a) < gold (t[i]?) - gold b) :
    RetrievedTranslation.stopped choose [] cap = some t := by
  apply stop_of_transferred encode predict motor choose t cap fits best
  intro i hi b hb
  exact lead_of_oscillation _ _ _ _ (margin i hi b hb)

namespace Counterexample

abbrev Label := Option (Fin 3)

def intended : Block Label := ![some 0, some 1, some 2, none]
def exchanged : Block Label := ![some 1, some 0, some 2, none]

/-- The first two positions have small margins. The third glyph and EOS can have
arbitrarily large margins. -/
def height (K : ℝ) : Block ℝ := ![1, 1, K, K]

noncomputable def rows (labels : Block Label) (K : ℝ) (j : Fin 4) (a : Label) : ℝ :=
  if a = labels j then height K j else 0

/-- All oracle choices are strictly correct and every actual logit changes by at
most one. Even the mean margin on the three *ink* positions can exceed the worst
pairwise perturbation (two) by an arbitrary amount. Pooling positions gives
identical score sums for every glyph and EOS. The actual unique greedy choices
nevertheless exchange the first two glyphs before emitting EOS at the right time. -/
theorem pooled_margin_loses_order (M : ℝ) :
    ∃ K : ℝ, (∀ j, 0 < height K j) ∧
      (∀ j b, b ≠ intended j →
        rows intended K j (intended j) - rows intended K j b = height K j) ∧
      M + 2 < (height K 0 + height K 1 + height K 2) / 3 ∧
      (∀ j a, |rows exchanged K j a - rows intended K j a| ≤ 1) ∧
      (∀ a, ∑ j, rows exchanged K j a = ∑ j, rows intended K j a) ∧
      (∀ j b, b ≠ exchanged j → rows exchanged K j b < rows exchanged K j (exchanged j)) ∧
      RetrievedTranslation.stopped (fun p => intended (slot p.length)) [] 3 = some [0,1,2] ∧
      RetrievedTranslation.stopped (fun p => exchanged (slot p.length)) [] 3 = some [1,0,2] ∧
      ([1,0,2] : List (Fin 3)) ≠ [0,1,2] := by
  let K := 4 * (|M| + 3)
  have hk : 0 < K := by dsimp [K]; positivity
  have pos (j : Fin 4) : 0 < height K j := by
    fin_cases j <;> simp [height, hk]
  refine ⟨K, pos, ?_, ?_, ?_, ?_, ?_, rfl, rfl, by decide⟩
  · intro j b hb
    simp [rows, hb]
  · simp [height, K]
    linarith [le_abs_self M, abs_nonneg M]
  · intro j a
    fin_cases j <;> simp [rows, intended, exchanged, height] <;> split_ifs <;> norm_num
  · intro a
    simp [Fin.sum_univ_four, rows, intended, exchanged, height, add_comm (if a = some 1 then (1:ℝ) else 0)]
  · intro j b hb
    simpa [rows, hb] using pos j

end Counterexample

end IlmTheory.OrderedBlock
