import IlmTheory.WordFrame
import IlmTheory.EditUtility

/-!
# Directed bilingual substitutions from visible training analogies

Words and signs can be identified by their native surfaces. At a fixed retrieved
template, the motor ranks placements of directed German replacements. Agreement
among the highest-ranked proposals is an observable property. Compositional
realization of the new source is a separate hypothesis.
-/

namespace IlmTheory.HieroglyphAnalogy

open WordFrame
open scoped BigOperators

variable {α β ι : Type*}

/-- The deduplicated best surfaces contain one answer precisely when some best
placement survives and every surviving placement paints that answer. -/
theorem top_surface_singleton_iff [DecidableEq β] (top : Finset ι) (surface : ι → β) (y : β) :
    top.image surface = {y} ↔ top.Nonempty ∧ ∀ i ∈ top, surface i = y := by
  constructor
  · intro he
    have hy : y ∈ top.image surface := he ▸ Finset.mem_singleton_self _
    obtain ⟨i, hi, _⟩ := Finset.mem_image.mp hy
    refine ⟨⟨i, hi⟩, fun j hj => ?_⟩
    exact Finset.mem_singleton.mp (he ▸ Finset.mem_image_of_mem surface hj)
  · rintro ⟨⟨i, hi⟩, hall⟩
    ext z
    constructor
    · intro hz
      obtain ⟨j, hj, rfl⟩ := Finset.mem_image.mp hz
      exact Finset.mem_singleton.mpr (hall j hj)
    · intro hz
      exact Finset.mem_image.mpr ⟨i, hi, (hall i hi).trans (Finset.mem_singleton.mp hz).symm⟩

/-- Two disjoint occurrences of the same old span may survive the rank tie.
Cancellation gives the exact test for whether replacing the first or the
second paints the same complete reply. The spans can have different lengths. -/
theorem repeated_placement_agreement (p old mid new s : List α) :
    paint new (p, mid ++ old ++ s) = paint new (p ++ old ++ mid, s) ↔
      new ++ mid ++ old = old ++ mid ++ new := by
  change (p ++ new ++ (mid ++ old ++ s)) = ((p ++ old ++ mid) ++ new ++ s) ↔ _
  have h (x y : List α) : p ++ (x ++ s) = p ++ (y ++ s) ↔ x = y := by simp
  simpa only [List.append_assoc] using h (new ++ mid ++ old) (old ++ mid ++ new)

/-- A repeated occurrence can split the winning surfaces; length-changing
edits can also make two different addresses yield one surface. -/
theorem repeated_placement_examples :
    paint [1] ([], [0]) ≠ paint [1] ([0], []) ∧
      paint [0, 0] ([], [0]) = paint [0, 0] ([0], []) := by decide

/-- A fixed target frame identifies the entire replaced native span. -/
theorem cancel_analogy_frame (f : Frame α) (a b : List α) :
    paint a f = paint b f ↔ a = b := by simp [paint]

/-- Words shared from the start up to the first mismatch. -/
def sharedFront [DecidableEq α] : List α → List α → List α
  | a :: as, b :: bs => if a = b then a :: sharedFront as bs else []
  | _, _ => []

/-- A genuine substitution whose two first words differ exposes its starting
address in the complete before/after pair. -/
theorem mismatching_heads_expose_prefix [DecidableEq α] (p s a b : List α)
    (ha : a ≠ []) (hb : b ≠ []) (hd : a.head? ≠ b.head?) :
    sharedFront (paint a (p, s)) (paint b (p, s)) = p := by
  induction p with
  | nil =>
    cases a with
    | nil => contradiction
    | cons x xs =>
      cases b with
      | nil => contradiction
      | cons y ys =>
        have h : x ≠ y := by simpa using hd
        simp [paint, sharedFront, h]
  | cons x xs ih => simpa [paint, sharedFront] using congrArg (List.cons x) ih

/-- For an admitted maximal German alignment, both boundary words differ.
Its full native before/after images recover both parts of the frame, even if
the old span occurs many times in the retrieved translation. -/
theorem native_frame_from_directed_edit [DecidableEq α] (f : Frame α) (a b : List α)
    (ha : a ≠ []) (hb : b ≠ []) (heads : a.head? ≠ b.head?)
    (tails : a.getLast? ≠ b.getLast?) :
    (sharedFront (paint a f) (paint b f),
      (sharedFront (paint a f).reverse (paint b f).reverse).reverse) = f := by
  obtain ⟨p,s⟩ := f
  have front := mismatching_heads_expose_prefix p s a b ha hb heads
  have rear := mismatching_heads_expose_prefix s.reverse p.reverse a.reverse b.reverse
    (by simpa using ha) (by simpa using hb) (by simpa using tails)
  have revPaint (w : List α) : (paint w (p,s)).reverse =
      paint w.reverse (s.reverse,p.reverse) := by simp [paint, List.reverse_append, List.append_assoc]
  rw [front, revPaint, revPaint, rear, List.reverse_reverse]

/-- Two admitted placements with identical before and after images necessarily
have the same frame, old word span and new word span. Independent TRAIN
witnesses for that one edit can still have different row addresses. -/
theorem authentic_edit_placement_unique [DecidableEq α] (f k : Frame α) (a b u v : List α)
    (ha : a ≠ []) (hb : b ≠ []) (hu : u ≠ []) (hv : v ≠ [])
    (h₁ : a.head? ≠ b.head?) (h₂ : a.getLast? ≠ b.getLast?)
    (h₃ : u.head? ≠ v.head?) (h₄ : u.getLast? ≠ v.getLast?)
    (before : paint a f = paint u k) (after : paint b f = paint v k) :
    f = k ∧ a = u ∧ b = v := by
  have lhs := native_frame_from_directed_edit f a b ha hb h₁ h₂
  rw [before, after, native_frame_from_directed_edit k u v hu hv h₃ h₄] at lhs
  subst k
  exact ⟨rfl, (cancel_analogy_frame f a u).mp before, (cancel_analogy_frame f b v).mp after⟩

/-- A training witness identifies the two target slot values when its observed
German prefix and suffix are the true frame. If realization factors through
these same slot values in the new context, and its true placement survives
among agreeing best proposals, their chosen reply translates the query. -/
theorem transfer_from_anchored_witness {C : Type*}
    (translate : C → Bool → List α) (slot : Bool → List α) (frame : C → Frame α)
    (w q : C) (old new out : List α) (survivors : Finset (Frame α))
    (trainFactor : ∀ b, translate w b = paint (slot b) (frame w))
    (queryFactor : ∀ b, translate q b = paint (slot b) (frame q))
    (before : translate w false = paint old (frame w))
    (after : translate w true = paint new (frame w))
    (kept : frame q ∈ survivors) (agree : ∀ f ∈ survivors, paint new f = out) :
    translate q false = paint old (frame q) ∧ translate q true = out := by
  have ho := (cancel_analogy_frame (frame w) (slot false) old).mp
    ((trainFactor false).symm.trans before)
  have hn := (cancel_analogy_frame (frame w) (slot true) new).mp
    ((trainFactor true).symm.trans after)
  exact ⟨by rw [queryFactor, ho], by rw [queryFactor, hn]; exact agree _ kept⟩

/-- Synthetic context-dependent neutralization. Each training frame c contains
its own marker followed by the same two distinct native slot values. In the
test frame the two possible laws differ only on the changed source. -/
def contextualReply (n : ℕ) (neutral : Bool) (c : ℕ) (changed : Bool) : List ℕ :=
  [2 + c, if changed && !(neutral && decide (n ≤ c)) then 1 else 0]

/-- Arbitrarily many unanimous training contexts plus the authentic new donor
leave open opposite gains for this edit. A deterministic answer on that
evidence cannot be exactly right in both worlds. -/
theorem unanimous_analogies_opposite_outcomes (n : ℕ) :
    (∀ c < n, ∀ neutral, contextualReply n neutral c false = [2 + c, 0] ∧
      contextualReply n neutral c true = [2 + c, 1]) ∧
    (∀ neutral, contextualReply n neutral n false = [2 + n, 0]) ∧
    contextualReply n false n true = [2 + n, 1] ∧
    contextualReply n true n true = [2 + n, 0] ∧
    ∀ answer, ¬ (answer = contextualReply n false n true ∧
                 answer = contextualReply n true n true) := by
  refine ⟨?_, ?_, rfl, by simp [contextualReply], ?_⟩
  · intro c hc neutral
    simp [contextualReply, Nat.not_le_of_lt hc]
  · intro neutral; rfl
  · rintro answer ⟨h₁, h₂⟩
    simpa [contextualReply] using h₁.symm.trans h₂

/-- Signed count of passages on which an acceptance judgment changes. -/
def verdict (b : Bool) : ℤ := if b then 1 else 0

def flips (rows : Finset ι) (fromAck toAck : ι → Bool) : ℤ :=
  ((rows.filter (fun i => fromAck i = false ∧ toAck i = true)).card : ℤ)

/-- Accepted-count difference is the number of gains less the number of losses
on the same rows. Both alternatives may be acceptable. -/
theorem accepted_difference_eq_flips (rows : Finset ι) (written copied : ι → Bool) :
    (∑ i ∈ rows, (verdict (written i) - verdict (copied i))) =
      flips rows copied written - flips rows written copied := by
  classical
  simp only [flips, Finset.card_filter, Nat.cast_sum, Nat.cast_ite,
    Nat.cast_one, Nat.cast_zero, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  cases h₁ : written i <;> cases h₂ : copied i <;> simp [h₁, h₂, verdict]

/-- On an edited row an incorrect identification can cost at most one credit.
Abstentions are removed exactly when the two judgments respect equal surfaces. -/
theorem source_error_ledger (rows : Finset ι) (active correct written copied : ι → Bool)
    (copyAgreement : ∀ i ∈ rows, active i = false → written i = copied i) :
    let good := rows.filter fun i => active i && correct i
    let bad := rows.filter fun i => active i && !(correct i)
    let net := ∑ i ∈ rows, (verdict (written i) - verdict (copied i))
    net = (flips good copied written - flips good written copied) +
          (flips bad copied written - flips bad written copied) ∧
    flips good copied written - flips good written copied - bad.card ≤ net := by
  classical
  dsimp only
  let delta := fun i => verdict (written i) - verdict (copied i)
  let good := rows.filter fun i => active i && correct i
  let bad := rows.filter fun i => active i && !(correct i)
  have partition : ∑ i ∈ rows, delta i = (∑ i ∈ good, delta i) + ∑ i ∈ bad, delta i := by
    simp only [good, bad, Finset.sum_filter, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i hi
    cases ha : active i <;> cases hc : correct i <;>
      simp [ha, hc, delta, copyAgreement i hi]
  have lower : -(bad.card : ℤ) ≤ ∑ i ∈ bad, delta i := by
    calc
      _ = ∑ _i ∈ bad, (-1 : ℤ) := by simp
      _ ≤ ∑ i ∈ bad, delta i := by
        apply Finset.sum_le_sum
        intro i _
        cases h₁ : written i <;> cases h₂ : copied i <;> simp [delta, h₁, h₂, verdict]
  have g := accepted_difference_eq_flips good written copied
  have b := accepted_difference_eq_flips bad written copied
  change ((∑ i ∈ rows, delta i) = _ ∧ _ ≤ (∑ i ∈ rows, delta i))
  rw [partition]
  refine ⟨congrArg₂ (· + ·) g b, ?_⟩
  change flips good copied written - flips good written copied - (bad.card : ℤ) ≤ _
  change (∑ i ∈ good, delta i) = _ at g
  omega

/-- A probability law may include arbitrary dependence between routing errors
and which German answers are acceptable. The signed gain on correct active
routes less the total mass of wrong active routes is a lower bound on the
actual policy gain, including its abstentions. -/
theorem routed_conditional_gain_floor [Fintype ι] (law : EditUtility.Law ι)
    (accept : ι → Option Unit → Bool) (active correct : ι → Bool)
    (copyAgreement : ∀ i, active i = false → accept i (some ()) = accept i none) :
    let delta := fun i => EditUtility.credit (accept i (some ())) - EditUtility.credit (accept i none)
    (∑ i, if active i && correct i then law.weight i * delta i else 0) -
      (∑ i, if active i && !(correct i) then law.weight i else 0) ≤
      EditUtility.conditionalGain law accept (some ()) := by
  dsimp only
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro i _
  cases ha : active i
  · simp [ha, copyAgreement i ha]
  · cases hc : correct i
    · have hl : -(1:ℝ) ≤ EditUtility.credit (accept i (some ())) - EditUtility.credit (accept i none) := by
        cases accept i (some ()) <;> cases accept i none <;> norm_num [EditUtility.credit]
      simpa [ha, hc] using mul_le_mul_of_nonneg_left hl (law.nonneg i)
    · simp [ha, hc]

/-- Among edits let q be correct-identification mass, g the mean paired gain
there and b the mean gain on misidentifications. The copy-relative gain is
positive for every possible b exactly above this threshold. Equality permits
zero gain, since b = -1 is realized by losing a correct copy every time. -/
theorem robust_directional_threshold (q g : ℝ) (hq : q ≤ 1) :
    (∀ b : ℝ, -1 ≤ b → b ≤ 1 → 0 < q*g + (1-q)*b) ↔ 1 < q*(1+g) := by
  constructor
  · intro h
    have hw := h (-1) le_rfl (by norm_num)
    linarith
  · intro h b hb _
    have hbound := mul_le_mul_of_nonneg_left hb (sub_nonneg.mpr hq)
    linarith

end IlmTheory.HieroglyphAnalogy
