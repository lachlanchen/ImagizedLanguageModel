import IlmTheory.Free

/-!
# Parallel commitments of native word images

Fix a source. A canvas has the predicted number of words plus one slots.
Each proposal chooses a FIT whole-word prototype or EOS, and a gap class.
The first-max head choices supply the proposal; their two chosen log
probabilities sum to its confidence. Every score and rank in a round sees the
same old canvas, including its masks. Only unfilled slots compete.

Exactness below means a stopped sequence of physical cells equal to a specified
target. The two unsuccessful readout statuses (cap and exhaustion without EOS)
are identified. The panel ceiling can also be applied to any fixed acceptance
predicate on completed canvases.
-/

namespace IlmTheory.MaskedWord

abbrev Canvas (n : ℕ) (A : Type*) := Fin n → Option A

structure Writer (n : ℕ) (A : Type*) where
  propose : ℕ → Canvas n A → Fin n → A
  confidence : ℕ → Canvas n A → Fin n → ℝ

variable {n : ℕ} {A : Type*}

/-- Passes are indexed from zero. On pass three no mask remains. -/
noncomputable def batch (w : Writer n A) (r : ℕ) (s : Canvas n A) : List (Fin n) :=
  let active := (List.ofFn (id : Fin n → Fin n)).filter fun i => (s i).isNone
  let c := w.confidence r s
  let ranked := active.mergeSort fun i j => decide (c j < c i ∨ (c i = c j ∧ i ≤ j))
  ranked.take (active.length - (3 - r) * n / 4)

/-- The number selected is the active count less the registered mask quota,
with natural subtraction also covering a canvas already below that quota. -/
theorem batch_size (w : Writer n A) (r : ℕ) (s : Canvas n A) :
    let m := ((List.ofFn (id : Fin n → Fin n)).filter fun i => (s i).isNone).length
    (batch w r s).length = m - (3-r)*n/4 := by
  simp [batch, Nat.min_eq_left (Nat.sub_le ..)]

/-- The final pass commits all remaining proposals, irrespective of their rank. -/
noncomputable def advance (w : Writer n A) (r : ℕ) (s : Canvas n A) : Canvas n A :=
  fun i => match s i with
    | some a => some a
    | none => if 3 ≤ r ∨ i ∈ batch w r s then some (w.propose r s i) else none

noncomputable def state (w : Writer n A) : ℕ → Canvas n A
  | 0 => fun _ => none
  | r+1 => advance w r (state w r)

noncomputable def finalChoice (w : Writer n A) (i : Fin n) : A :=
  (state w 3 i).getD (w.propose 3 (state w 3) i)

theorem fourth_pass_full (w : Writer n A) (i : Fin n) :
    state w 4 i = some (finalChoice w i) := by
  change advance w 3 (state w 3) i = _
  cases h : state w 3 i <;> simp [advance, finalChoice, h]

/-- Every previously committed pair, including its physical gap, is immutable. -/
theorem commitment_persists (w : Writer n A) {k r : ℕ} (h : k ≤ r)
    {i : Fin n} {a : A} (fixed : state w k i = some a) : state w r i = some a := by
  induction h with
  | refl => exact fixed
  | step _ ih => simp [state, advance, ih]

/-- Agreement on any chosen set of slots through the final pass is equivalent to
agreement at the instant each of those slots is first committed. -/
theorem selected_slots_iff (w : Writer n A) (needed : Fin n → Prop) (ref : Fin n → A) :
    (∀ i, needed i → finalChoice w i = ref i) ↔
    ∀ r < 4, ∀ i, needed i → state w r i = none →
      (3 ≤ r ∨ i ∈ batch w r (state w r)) → w.propose r (state w r) i = ref i := by
  constructor
  · intro h r hr i hi mask picked
    have new : state w (r+1) i = some (w.propose r (state w r) i) := by
      simp [state, advance, mask, picked]
    have last := commitment_persists w (show r+1 ≤ 4 by omega) new
    rw [fourth_pass_full, h i hi] at last
    exact (Option.some.inj last).symm
  · intro wins i hi
    have inv (k : ℕ) (hk : k ≤ 4) : ∀ a, state w k i = some a → a = ref i := by
      induction k with
      | zero => simp [state]
      | succ k ih =>
        intro a ha
        cases old : state w k i with
        | some b =>
          have eq : b = a := Option.some.inj (by simpa [state, advance, old] using ha)
          exact eq ▸ ih (by omega) b old
        | none =>
          by_cases picked : 3 ≤ k ∨ i ∈ batch w k (state w k)
          · have eq : w.propose k (state w k) i = a := Option.some.inj
              (by simpa [state, advance, old, picked] using ha)
            exact eq ▸ wins k (by omega) i hi old picked
          · simp [state, advance, old, picked] at ha
    exact inv 4 le_rfl _ (fourth_pass_full w i)

/-- Strict margins are sufficient under any first-max tie convention. Winners
are required only for newly committed, observable slots on the actual canvas. -/
theorem exact_of_commit_margins (w : Writer n A) (needed : Fin n → Prop)
    (ref : Fin n → A) (accept : (Fin n → A) → Prop)
    (enough : ∀ x, (∀ i, needed i → x i = ref i) → accept x)
    (score : ℕ → Canvas n A → Fin n → A → ℝ)
    (best : ∀ r s i a, score r s i a ≤ score r s i (w.propose r s i))
    (lead : ∀ r < 4, ∀ i, needed i → state w r i = none →
      (3 ≤ r ∨ i ∈ batch w r (state w r)) →
      ∀ b ≠ ref i, score r (state w r) i b < score r (state w r) i (ref i)) :
    accept (finalChoice w) := by
  apply enough
  apply (selected_slots_iff w needed ref).2
  intro r hr i hi mask picked
  by_contra bad
  exact (not_lt_of_ge (best r (state w r) i (ref i))) (lead r hr i hi mask picked _ bad)

/-- Strict leads in the two heads imply a strict lead for their summed score,
even against a rival that shares one of the two components. -/
theorem word_gap_lead {W G : Type*} (u : W → ℝ) (v : G → ℝ) (a : W) (b : G)
    (hu : ∀ x ≠ a, u x < u a) (hv : ∀ y ≠ b, v y < v b)
    (p : W × G) (h : p ≠ (a,b)) : u p.1 + v p.2 < u a + v b := by
  rcases p with ⟨x,y⟩
  by_cases hx : x = a
  · subst x
    exact add_lt_add_left (hv y (fun e => h (by simp [e]))) _
  · by_cases hy : y = b
    · subst y; exact add_lt_add_right (hu x hx) _
    · exact add_lt_add (hu x hx) (hv y hy)

/-- A separately normalized majority in each head is one measurable way to
certify the two strict component winners; it is stronger than necessary. -/
theorem word_gap_majorities {W G : Type*} [Fintype W] [Fintype G]
    [DecidableEq W] [DecidableEq G] (u : W → ℝ) (v : G → ℝ)
    (hu : ∀ x, 0 ≤ u x) (hv : ∀ y, 0 ≤ v y)
    (su : ∑ x, u x = 1) (sv : ∑ y, v y = 1) (a : W) (b : G)
    (ma : 1 / 2 < u a) (mb : 1 / 2 < v b) :
    (∀ x ≠ a, u x < u a) ∧ (∀ y ≠ b, v y < v b) :=
  ⟨fun x hx => Free.minority_lt u hu su a x hx ma, fun y hy => Free.minority_lt v hv sv b y hy mb⟩

/-- A legal assignment can still produce an accepted stopped image while
respecting every already committed pair. Finite native vocabularies make the
existential a finite test. Uncommitted proposals impose no constraint. -/
def Viable (accept : (Fin n → A) → Prop) (s : Canvas n A) : Prop :=
  ∃ x, accept x ∧ ∀ i a, s i = some a → x i = a

theorem viable_antitone (w : Writer n A) (accept : (Fin n → A) → Prop)
    {k r : ℕ} (h : k ≤ r) : Viable accept (state w r) → Viable accept (state w k) := by
  rintro ⟨x,hx,hc⟩
  exact ⟨x,hx,fun i a ha => hc i a (commitment_persists w h ha)⟩

theorem viable_empty (w : Writer n A) (accept : (Fin n → A) → Prop) :
    Viable accept (state w 0) ↔ ∃ x, accept x := by simp [Viable, state]

theorem viable_full (w : Writer n A) (accept : (Fin n → A) → Prop) :
    Viable accept (state w 4) ↔ accept (finalChoice w) := by
  constructor
  · rintro ⟨x,hx,hm⟩
    have eq : x = finalChoice w := funext fun i => hm i _ (fourth_pass_full w i)
    exact eq ▸ hx
  · intro h
    exact ⟨_,h,fun i a ha => Option.some.inj ((fourth_pass_full w i).symm.trans ha)⟩

/-- An observed commitment rules out the whole image if every rendering of it
requires a different pair at that slot. A disagreement with just one chosen
segmentation does not meet this hypothesis. -/
theorem incompatible_commit_prevents_repair (w : Writer n A) (accept : (Fin n → A) → Prop)
    {r : ℕ} (hr : r ≤ 4) {i : Fin n} {a : A} (committed : state w r i = some a)
    (excluded : ∀ x, accept x → x i ≠ a) : ¬accept (finalChoice w) := by
  intro ok
  obtain ⟨x,hx,agrees⟩ := viable_antitone w accept hr ((viable_full w accept).2 ok)
  exact excluded x hx (agrees i a committed)

/-- The unique batch in which the last acceptable completion is lost.
Simultaneous commitments need not have a unique offending slot. -/
def FirstLoss (w : Writer n A) (accept : (Fin n → A) → Prop) (r : ℕ) : Prop :=
  r < 4 ∧ Viable accept (state w r) ∧ ¬ Viable accept (state w (r+1))

theorem first_loss_iff (w : Writer n A) (accept : (Fin n → A) → Prop) :
    (∃ x, accept x) ∧ ¬ accept (finalChoice w) ↔ ∃! r, FirstLoss w accept r := by
  classical
  constructor
  · rintro ⟨possible,miss⟩
    have start := (viable_empty w accept).2 possible
    have stop : ¬ Viable accept (state w 4) := fun h => miss ((viable_full w accept).1 h)
    have ex : ∃ k, ¬ Viable accept (state w k) := ⟨4,stop⟩
    let k := Nat.find ex
    have hk : ¬ Viable accept (state w k) := Nat.find_spec ex
    have pos : 0 < k := Nat.pos_of_ne_zero (fun e => hk (e ▸ start))
    have bound : k ≤ 4 := Nat.find_min' ex stop
    have prev : Viable accept (state w (k-1)) := by
      by_contra h
      have : k ≤ k-1 := Nat.find_min' ex h
      omega
    have succ : k-1+1 = k := by omega
    refine ⟨k-1, ⟨by omega,prev,by rwa [succ]⟩, ?_⟩
    rintro r ⟨_,live,dead⟩
    have lo : k ≤ r+1 := Nat.find_min' ex dead
    have hi : r < k := lt_of_not_ge (fun h => hk (viable_antitone w accept h live))
    omega
  · rintro ⟨r,⟨hr,live,dead⟩,_⟩
    exact ⟨(viable_empty w accept).1 (viable_antitone w accept (Nat.zero_le _) live),
      fun h => dead (viable_antitone w accept (by omega) ((viable_full w accept).2 h))⟩

variable {W G X : Type*}

abbrev Action (W G : Type*) := Option W × G

/-- Read the first EOS, emitting even its gap. Exhaustion without EOS fails.
The type W indexes exactly the available FIT prototypes, with no copy action. -/
def draw (word : W → List X) (gap : G → List X) : List (Action W G) → Option (List X)
  | [] => none
  | (none,g) :: _ => some (gap g)
  | (some w,g) :: rest => (draw word gap rest).map (fun t => gap g ++ word w ++ t)

/-- Only successful stops matter for exact complete outputs. Crossing the cell
cap mid-gap or mid-word fails, even if the truncated ink equals the target. -/
def stoppedImage (word : W → List X) (gap : G → List X) (cap : ℕ)
    (slots : List (Action W G)) : Option (List X) :=
  (draw word gap slots).bind fun ink => if ink.length ≤ cap then some ink else none

theorem stopped_image_iff (word : W → List X) (gap : G → List X) (cap : ℕ)
    (slots : List (Action W G)) (t : List X) :
    stoppedImage word gap cap slots = some t ↔ draw word gap slots = some t ∧ t.length ≤ cap := by
  cases h : draw word gap slots with
  | none => simp [stoppedImage,h]
  | some xs =>
    by_cases fits : xs.length ≤ cap
    · simp [stoppedImage,h,fits]; rintro rfl; exact fits
    · simp [stoppedImage,h,fits]; rintro rfl; omega

/-- Ordered goal cells consisting of each gap and word, then the final EOS gap. -/
def targetInk (word : W → List X) (gap : G → List X) (words : List (W × G)) (endGap : G) :
    List X := (words.bind fun p => gap p.2 ++ word p.1) ++ gap endGap

/-- Once the target word/gap pairs and its EOS gap are right, any slots
allocated after that EOS are invisible, including independently wrong pairs. -/
theorem draw_through_eos (word : W → List X) (gap : G → List X) (words : List (W × G))
    (endGap : G) (suffix : List (Action W G)) :
    draw word gap (words.map (fun p => (some p.1,p.2)) ++ (none,endGap) :: suffix) =
      some (targetInk word gap words endGap) := by
  induction words with
  | nil => simp [draw,targetInk]
  | cons p rest ih => simp [draw, ih, targetInk, List.append_assoc]

/-- Concrete reference certificate at the actual predicted width. When the
length head is exact, the reference consists of all word slots and one EOS.
The same proof works with extra allocated slots following that EOS. -/
theorem native_exact_of_margins (w : Writer n (Action W G)) (word : W → List X)
    (gap : G → List X) (cap : ℕ) (words : List (W × G)) (endGap : G)
    (fits : (targetInk word gap words endGap).length ≤ cap)
    (ref : Fin n → Action W G) (suffix : List (Action W G))
    (layout : List.ofFn ref = words.map (fun p => (some p.1,p.2)) ++ (none,endGap) :: suffix)
    (score : ℕ → Canvas n (Action W G) → Fin n → Action W G → ℝ)
    (best : ∀ r s i a, score r s i a ≤ score r s i (w.propose r s i))
    (lead : ∀ r < 4, ∀ i : Fin n, i.val ≤ words.length → state w r i = none →
      (3 ≤ r ∨ i ∈ batch w r (state w r)) →
      ∀ b ≠ ref i, score r (state w r) i b < score r (state w r) i (ref i)) :
    stoppedImage word gap cap (List.ofFn (finalChoice w)) = some (targetInk word gap words endGap) := by
  refine exact_of_commit_margins w (fun i => i.val ≤ words.length) ref
    (fun x => stoppedImage word gap cap (List.ofFn x) = some (targetInk word gap words endGap))
    ?_ score best lead
  intro x agree
  let k := words.length+1
  have pre : (List.ofFn x).take k = (List.ofFn ref).take k := by
    apply List.ext_getElem
    · simp
    · intro i hi hj
      have hz : i < k ∧ i < n := by simpa [Nat.lt_min] using hi
      simp only [List.getElem_take', List.getElem_ofFn]
      exact agree ⟨i,hz.2⟩ (show i ≤ words.length from Nat.le_of_lt_succ hz.1)
  have hpre : (List.ofFn x).take k = words.map (fun p => (some p.1,p.2)) ++ [(none,endGap)] := by
    rw [pre,layout,← List.singleton_append,← List.append_assoc]
    apply List.take_left'
    simp [k]
  apply (stopped_image_iff ..).2
  refine ⟨?_,fits⟩
  rw [← List.take_append_drop k (List.ofFn x),hpre,List.append_assoc]
  exact draw_through_eos ..

open Classical

/-- Count distinct row indices. Bound stopped successes by completions consistent
with each observed commitment batch, then by unrestricted assignments at the
predicted length, then by the same finite vocabulary across allowable lengths.
Acceptance can test the actual stopped physical image, including its cap. -/
theorem commitment_ceilings {I : Type*} (rows : Finset I) (widths : Finset ℕ)
    (width observed : I → ℕ) (w : ∀ i, Writer (width i) A)
    (accept : ∀ (_ : I) (k : ℕ), (Fin k → A) → Prop)
    (hw : ∀ i ∈ rows, width i ∈ widths) (hr : ∀ i ∈ rows, observed i ≤ 4) :
    let pred := fun i => accept i (width i)
    let exactRows := {i ∈ rows | pred i (finalChoice (w i))}
    let surviving := {i ∈ rows | Viable (pred i) (state (w i) (observed i))}
    let atWidth := {i ∈ rows | ∃ x, pred i x}
    let inVocab := {i ∈ rows | ∃ k ∈ widths, ∃ x, accept i k x}
    exactRows.card ≤ surviving.card ∧ surviving.card ≤ atWidth.card ∧ atWidth.card ≤ inVocab.card := by
  classical
  dsimp only
  refine ⟨Finset.card_le_card ?_, Finset.card_le_card ?_, Finset.card_le_card ?_⟩
  · intro i hi
    obtain ⟨h,s⟩ := Finset.mem_filter.mp hi
    exact Finset.mem_filter.mpr ⟨h,viable_antitone (w i) _ (hr i h) ((viable_full (w i) _).2 s)⟩
  · intro i hi
    obtain ⟨h,x,ok,_⟩ := Finset.mem_filter.mp hi
    exact Finset.mem_filter.mpr ⟨h,x,ok⟩
  · intro i hi
    obtain ⟨h,x,ok⟩ := Finset.mem_filter.mp hi
    exact Finset.mem_filter.mpr ⟨h,width i,hw i h,x,ok⟩

private theorem cons_viable (P : (Fin (n+1) → A) → Prop) (s : Canvas (n+1) A) :
    Viable P s ↔ ∃ a, (∀ b, s 0 = some b → a = b) ∧
      Viable (fun xs => P (Fin.cons a xs)) (fun i => s i.succ) := by
  constructor
  · rintro ⟨x,hx,ok⟩
    refine ⟨x 0,ok 0,fun j => x j.succ,?_,fun j => ok j.succ⟩
    exact (Fin.cons_self_tail x).symm ▸ hx
  · rintro ⟨a,ha,x,hx,ok⟩
    refine ⟨Fin.cons a x,hx,?_⟩
    intro i
    refine Fin.cases ?_ (fun j => ?_) i
    · simpa using ha
    · simpa using ok j

/-- Native decomposition oracle, one remaining slot at a time. A fixed slot
may use only its logged pair. EOS must paint exactly the remaining target with
its gap. A word consumes its gap and whole run, possibly with zero gap, then
the same test recurs on the suffix. With zero slots, draw [] fails. Apply the
cell cap once to the total target via stopped_image_iff. -/
theorem decomposition_step (word : W → List X) (gap : G → List X)
    (s : Canvas (n+1) (Action W G)) (t : List X) :
    Viable (fun x => draw word gap (List.ofFn x) = some t) s ↔
    ∃ a : Action W G, (∀ b, s 0 = some b → a = b) ∧
      match a.1 with
      | none => gap a.2 = t
      | some w => ∃ rest, gap a.2 ++ word w ++ rest = t ∧
          Viable (fun x => draw word gap (List.ofFn x) = some rest) (fun i => s i.succ) := by
  rw [cons_viable]
  apply exists_congr
  rintro ⟨w,g⟩
  apply and_congr_right
  intro _
  cases w with
  | none =>
    constructor
    · rintro ⟨x,hx,_⟩
      simpa [List.ofFn_succ,draw] using hx
    · intro he
      refine ⟨fun i => (s i.succ).getD (none,g), ?_, ?_⟩
      · simpa [List.ofFn_succ,draw] using he
      · intro i a ha; simp [ha]
  | some w =>
    constructor
    · rintro ⟨x,hx,ok⟩
      rw [List.ofFn_succ] at hx
      cases h : draw word gap (List.ofFn x) with
      | none => simp [draw,h] at hx
      | some rest => exact ⟨rest,by simpa [draw,h] using hx,x,h,ok⟩
    · rintro ⟨rest,he,x,hx,ok⟩
      refine ⟨x,?_,ok⟩
      change draw word gap (List.ofFn (Fin.cons (some w,g) x)) = some t
      rw [List.ofFn_succ]
      simpa [draw,hx] using he

/-- With no remaining slot, even an empty unread suffix cannot obtain an EOS. -/
theorem decomposition_exhausted (word : W → List X) (gap : G → List X)
    (s : Canvas 0 (Action W G)) (t : List X) :
    ¬Viable (fun x => draw word gap (List.ofFn x) = some t) s := by
  rintro ⟨x,hx,_⟩
  simp [draw] at hx

/-- Two one-cell prototypes with zero intervening gap paint a two-cell word
unavailable as a single prototype. An extra post-EOS slot is harmless and the
one-cell EOS gap is part of the target, which lands exactly at the cap. -/
theorem fused_prototypes_stop_exactly :
    let word : Bool → List ℕ := fun b => if b then [2] else [1]
    let gap : Bool → List ℕ := fun b => if b then [0] else []
    (∀ w, word w ≠ [1,2]) ∧
    stoppedImage word gap 3 [(some false,false),(some true,false),(none,true),(some false,true)] =
      some [1,2,0] := by decide

namespace Repair

/-- Two slots of equal confidence. The all-mask proposal lacks EOS. Seeing
the committed first word changes the second proposal to EOS. -/
def toy : Writer 2 (Action Unit Unit) where
  confidence := fun _ _ _ => 0
  propose := fun _ s i => (if i = 0 ∨ (s 0).isNone then some () else none, ())

theorem deferred_stop_repairs :
    let ink := stoppedImage (fun _ : Unit => [true]) (fun _ : Unit => []) 192
    ink (List.ofFn (toy.propose 0 (state toy 0))) = none ∧
    batch toy 0 (state toy 0) = [0] ∧
    ink (List.ofFn (finalChoice toy)) = some [true] := by
  have pick : batch toy 0 (state toy 0) = [0] := by
    simp [batch,toy,state]
    rw [List.mergeSort_of_sorted (by decide)]
    rfl
  have first : state toy 1 0 = some (some (),()) := by
    change advance toy 0 (state toy 0) 0 = _
    simp only [advance,pick]
    simp [state,toy]
  have still : state toy 1 1 = none := by
    change advance toy 0 (state toy 0) 1 = _
    simp only [advance,pick]
    simp [state]
  have left : finalChoice toy 0 = (some (),()) := by
    exact Option.some.inj ((fourth_pass_full toy 0).symm.trans
      (commitment_persists toy (show 1 ≤ 4 by decide) first))
  have right : finalChoice toy 1 = (none,()) := by
    have inv (k : ℕ) (hk : 1 ≤ k) :
        state toy k 1 = none ∨ state toy k 1 = some (none,()) := by
      induction hk with
      | refl => exact Or.inl still
      | @step k hk ih =>
        have saved := commitment_persists toy hk first
        rcases ih with m | m
        · simp only [state,advance,m]
          split
          · right
            change some (if (1 : Fin 2) = 0 ∨ (state toy k 0).isNone then some () else none, ()) = _
            simp [saved]
          · exact Or.inl rfl
        · exact Or.inr (commitment_persists toy (Nat.le_succ k) m)
    simpa [fourth_pass_full] using inv 4 (by decide)
  refine ⟨?_,pick,?_⟩
  · simp [toy, state, List.ofFn_succ, stoppedImage, draw]
  · simp [List.ofFn_succ, left, right, stoppedImage, draw]

end Repair

end IlmTheory.MaskedWord
