import Mathlib
import IlmTheory.Bag

/-!
# What a reader keeps when the order of its past is destroyed

`IlmTheory.Bag` says when the superposed image of a past holds all that the past tells: when the
source does not depend on the order of its signs. Whether a text is such a source far back can be
measured on tables over kinds of sign. For single tokens there are no tables, but there is a trained
reader, and it can be given a past with its far signs in another order. This file says what such a
measurement proves and what it cannot.

* **A mean of predictions is a prediction, and loses no more than the mean** (`meanPrediction_sum`,
  `loss_of_mean_le_mean_loss`): if a reader's prediction depends on a draw of chance, the mean of its
  predictions over the draws sums to one, and its loss on any answer is at most the mean of the losses.
* **The reader averaged over the orders of a past reads only the image** (`symmetrised_of_perm`,
  `exists_reading_of_image_symmetrised`): give a reader the signs of a past in every order and average
  what it says. The result is the same for two pasts with the same signs, so it is one reading of the
  superposed image. It sums to one (`symmetrised_sum`), and it is the reader itself where the reader
  did not use the order (`symmetrised_of_order_free`, `symmetrised_predictive_of_exchangeable`).
* **What a shuffled past certifies** (`loss_of_symmetrised_le`,
  `exists_bag_reader_within_shuffled_loss`, `bag_reader_expected_loss_le`): for any reader whatever,
  there is a reading of the image whose loss on every case is at most the reader's mean loss over the
  orders of the past. So the loss a trained reader has when its far signs are shuffled is an upper
  bound on the loss of the best reader of a bag, and the rise in its loss under shuffling is an upper
  bound on what order is worth beyond a bag, against that reader (`order_worth_le`).
* **What it cannot certify** (`exists_bag_reader_equal_on_sorted`, `shuffled_loss_can_overstate`): a
  rise under shuffling does not show that order is needed. On pasts that stand in one fixed order,
  every reader is equalled by a reading of the image, whatever it does to pasts in other orders; and
  there is a reader that loses a bit on a shuffled past where a reading of the image loses nothing.
  The bound has one side.
-/

namespace IlmTheory.Shuffle

open IlmTheory.Operators IlmTheory.Bag

section Mean

variable {Ω : Type*} [Fintype Ω] {Y : Type*}

/-- The mean of what a reader says over draws of chance: `μ ω` is the weight of the draw `ω` and
`p ω y` what the reader then gives the answer `y`. -/
def meanPrediction (μ : Ω → ℝ) (p : Ω → Y → ℝ) (y : Y) : ℝ := ∑ ω, μ ω * p ω y

/-- The mean of predictions is a prediction: it sums to one. -/
theorem meanPrediction_sum [Fintype Y] (μ : Ω → ℝ) (p : Ω → Y → ℝ) (hμ : ∑ ω, μ ω = 1)
    (hp : ∀ ω, ∑ y, p ω y = 1) : ∑ y, meanPrediction μ p y = 1 := by
  unfold meanPrediction
  rw [Finset.sum_comm]
  have h : ∀ ω ∈ (Finset.univ : Finset Ω), ∑ y, μ ω * p ω y = μ ω := fun ω _ => by
    rw [← Finset.mul_sum, hp ω, mul_one]
  rw [Finset.sum_congr rfl h, hμ]

/-- **A mean of predictions loses no more than the mean of the losses.** -/
theorem loss_of_mean_le_mean_loss (μ : Ω → ℝ) (p : Ω → Y → ℝ) (hμ : ∑ ω, μ ω = 1)
    (hμ0 : ∀ ω, 0 ≤ μ ω) (y : Y) (hp : ∀ ω, 0 < p ω y) :
    -Real.log (meanPrediction μ p y) ≤ ∑ ω, μ ω * -Real.log (p ω y) := by
  have h := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := Finset.univ) (w := μ)
    (p := fun ω => p ω y) (fun ω _ => hμ0 ω) hμ (fun ω _ => Set.mem_Ioi.2 (hp ω))
  simp only [smul_eq_mul] at h
  have e : ∑ ω, μ ω * -Real.log (p ω y) = -∑ ω, μ ω * Real.log (p ω y) := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun ω _ => by ring
  rw [e]
  unfold meanPrediction
  linarith

end Mean

section Orders

variable {ι : Type*} [DecidableEq ι] {Y : Type*}

/-- The orders in which the signs of a past can stand. -/
def orders (l : List ι) : Finset (List ι) := l.permutations.toFinset

theorem mem_orders {l π : List ι} : π ∈ orders l ↔ π.Perm l := by
  unfold orders
  rw [List.mem_toFinset, List.mem_permutations]

/-- Two pasts with the same signs have the same orders. -/
theorem orders_of_perm {l l' : List ι} (h : l.Perm l') : orders l = orders l' := by
  ext π
  rw [mem_orders, mem_orders]
  exact ⟨fun hp => hp.trans h, fun hp => hp.trans h.symm⟩

theorem self_mem_orders (l : List ι) : l ∈ orders l := mem_orders.2 (List.Perm.refl l)

theorem orders_card_pos (l : List ι) : 0 < ((orders l).card : ℝ) := by
  exact_mod_cast Finset.card_pos.2 ⟨l, self_mem_orders l⟩

/-- A reader given the signs of a past in every order, and what it says averaged. -/
noncomputable def symmetrised (r : List ι → Y → ℝ) (l : List ι) (y : Y) : ℝ :=
  (∑ π in orders l, r π y) / (orders l).card

/-- The averaged reader says the same of two pasts with the same signs. -/
theorem symmetrised_of_perm (r : List ι → Y → ℝ) {l l' : List ι} (h : l.Perm l') (y : Y) :
    symmetrised r l y = symmetrised r l' y := by
  unfold symmetrised
  rw [orders_of_perm h]

/-- **The averaged reader reads only the image.** Whatever the reader, what it says averaged over the
orders of a past is one function of the superposed image of the past. -/
theorem exists_reading_of_image_symmetrised (r : List ι → Y → ℝ) :
    ∃ g : (ι → ℝ) → Y → ℝ,
      ∀ (l : List ι) (y : Y), symmetrised r l y = g (superposed (l : Multiset ι)) y := by
  classical
  refine ⟨fun v y => if h : ∃ l : List ι, superposed (l : Multiset ι) = v
    then symmetrised r h.choose y else 0, fun l y => ?_⟩
  have h : ∃ l' : List ι, superposed (l' : Multiset ι) = superposed (l : Multiset ι) := ⟨l, rfl⟩
  simp only [dif_pos h]
  exact symmetrised_of_perm r (Multiset.coe_eq_coe.1 (superposed_injective h.choose_spec).symm) y

/-- The averaged reader's predictions sum to one where the reader's do. -/
theorem symmetrised_sum [Fintype Y] (r : List ι → Y → ℝ) (l : List ι)
    (hr : ∀ π ∈ orders l, ∑ y, r π y = 1) : ∑ y, symmetrised r l y = 1 := by
  unfold symmetrised
  rw [← Finset.sum_div, Finset.sum_comm, Finset.sum_congr rfl hr, Finset.sum_const, nsmul_eq_mul,
    mul_one]
  exact div_self (orders_card_pos l).ne'

/-- Where the reader did not use the order, averaging over orders changes nothing. -/
theorem symmetrised_of_order_free (r : List ι → Y → ℝ) (l : List ι) (y : Y)
    (h : ∀ π ∈ orders l, r π y = r l y) : symmetrised r l y = r l y := by
  unfold symmetrised
  rw [Finset.sum_congr rfl h, Finset.sum_const, nsmul_eq_mul]
  have hc := (orders_card_pos l).ne'
  field_simp

/-- The exact reader of a source that does not depend on the order of its signs loses nothing when
its past is shuffled. -/
theorem symmetrised_predictive_of_exchangeable (p : List ι → ℝ) (hp : Exchangeable p) (l : List ι)
    (y : ι) : symmetrised (predictive p) l y = predictive p l y :=
  symmetrised_of_order_free (predictive p) l y fun _ hπ =>
    predictive_of_perm p hp (mem_orders.1 hπ) y

/-- **The averaged reader loses no more than the reader does on a shuffled past.** Its loss on an
answer is at most the mean, over the orders of the past, of the reader's loss. -/
theorem loss_of_symmetrised_le (r : List ι → Y → ℝ) (l : List ι) (y : Y)
    (hr : ∀ π ∈ orders l, 0 < r π y) :
    -Real.log (symmetrised r l y) ≤ (∑ π in orders l, -Real.log (r π y)) / (orders l).card := by
  have hc := orders_card_pos l
  have h := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := orders l)
    (w := fun _ => 1 / ((orders l).card : ℝ)) (p := fun π => r π y)
    (fun _ _ => by positivity)
    (by rw [Finset.sum_const, nsmul_eq_mul]; field_simp)
    (fun π hπ => Set.mem_Ioi.2 (hr π hπ))
  simp only [smul_eq_mul] at h
  have e1 : ∑ π in orders l, 1 / ((orders l).card : ℝ) * r π y = symmetrised r l y := by
    unfold symmetrised
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun π _ => by ring
  have e2 : ∑ π in orders l, 1 / ((orders l).card : ℝ) * Real.log (r π y)
      = -((∑ π in orders l, -Real.log (r π y)) / (orders l).card) := by
    rw [Finset.sum_neg_distrib, neg_div, neg_neg, Finset.sum_div]
    exact Finset.sum_congr rfl fun π _ => by ring
  rw [e1, e2] at h
  linarith

/-- **What a shuffled past certifies.** For any reader of a context and a past, there is a reader of
the context and the superposed image of the past, a prediction for every image, whose loss on every
case is at most the first reader's mean loss over the orders of the past. The loss of a trained
reader on shuffled pasts is an upper bound on the loss of the best reader of a bag. -/
theorem exists_bag_reader_within_shuffled_loss {C : Type*} [Fintype Y] (r : C → List ι → Y → ℝ)
    (hsum : ∀ c π, ∑ y, r c π y = 1) (hpos : ∀ c π y, 0 < r c π y) :
    ∃ g : C → (ι → ℝ) → Y → ℝ,
      (∀ c (l : List ι), ∑ y, g c (superposed (l : Multiset ι)) y = 1) ∧
      ∀ c (l : List ι) y, -Real.log (g c (superposed (l : Multiset ι)) y)
        ≤ (∑ π in orders l, -Real.log (r c π y)) / (orders l).card := by
  choose g hg using fun c => exists_reading_of_image_symmetrised (r c)
  refine ⟨g, fun c l => ?_, fun c l y => ?_⟩
  · have e : ∀ y ∈ (Finset.univ : Finset Y), g c (superposed (l : Multiset ι)) y = symmetrised (r c) l y :=
      fun y _ => (hg c l y).symm
    rw [Finset.sum_congr rfl e]
    exact symmetrised_sum (r c) l fun π _ => hsum c π
  · rw [← hg c l y]
    exact loss_of_symmetrised_le (r c) l y fun π _ => hpos c π y

/-- The same over any weighted set of cases: the mean loss of that reader of the image is at most
the mean loss of the first reader with the pasts shuffled. -/
theorem bag_reader_expected_loss_le {C K : Type*} [Fintype Y] [Fintype K] (r : C → List ι → Y → ℝ)
    (hsum : ∀ c π, ∑ y, r c π y = 1) (hpos : ∀ c π y, 0 < r c π y) :
    ∃ g : C → (ι → ℝ) → Y → ℝ,
      (∀ c (l : List ι), ∑ y, g c (superposed (l : Multiset ι)) y = 1) ∧
      ∀ (ρ : K → ℝ) (ctx : K → C) (past : K → List ι) (next : K → Y), (∀ k, 0 ≤ ρ k) →
        ∑ k, ρ k * -Real.log (g (ctx k) (superposed (past k : Multiset ι)) (next k))
          ≤ ∑ k, ρ k * ((∑ π in orders (past k), -Real.log (r (ctx k) π (next k)))
              / (orders (past k)).card) := by
  obtain ⟨g, hg1, hg2⟩ := exists_bag_reader_within_shuffled_loss r hsum hpos
  exact ⟨g, hg1, fun ρ ctx past next hρ => Finset.sum_le_sum fun k _ =>
    mul_le_mul_of_nonneg_left (hg2 (ctx k) (past k) (next k)) (hρ k)⟩

/-- **What order is worth, bounded.** If a reader's loss is `inOrder` with pasts as they stood and a
reader of the image has loss at most `shuffled`, that reader of the image is behind the first by at
most the rise under shuffling. -/
theorem order_worth_le {bag inOrder shuffled : ℝ} (h : bag ≤ shuffled) :
    bag - inOrder ≤ shuffled - inOrder := by linarith

end Orders

section OneSide

variable {ι : Type*} [DecidableEq ι] [LinearOrder ι] {Y : Type*}

/-- **A rise under shuffling does not show that order is needed.** On pasts that stand in sorted
order, every reader is equalled by one reading of the image, whatever the reader does to pasts in
other orders. -/
theorem exists_bag_reader_equal_on_sorted (r : List ι → Y → ℝ) :
    ∃ g : (ι → ℝ) → Y → ℝ,
      ∀ (l : List ι) (y : Y), l.Sorted (· ≤ ·) → r l y = g (superposed (l : Multiset ι)) y := by
  classical
  refine ⟨fun v y => if h : ∃ l : List ι, l.Sorted (· ≤ ·) ∧ superposed (l : Multiset ι) = v
    then r h.choose y else 0, fun l y hl => ?_⟩
  have h : ∃ l' : List ι, l'.Sorted (· ≤ ·) ∧ superposed (l' : Multiset ι) = superposed (l : Multiset ι) :=
    ⟨l, hl, rfl⟩
  simp only [dif_pos h]
  have hperm : h.choose.Perm l := Multiset.coe_eq_coe.1 (superposed_injective h.choose_spec.2)
  rw [List.eq_of_perm_of_sorted hperm h.choose_spec.1 hl]

end OneSide

section Example

/-- A reader that is sure of `true` after `[false, true]` and has no idea after `[true, false]`. -/
noncomputable def fussy : List Bool → Bool → ℝ := fun l y =>
  if l = [false, true] then (if y = true then 1 else 0) else 1 / 2

theorem orders_false_true : orders [false, true] = {[false, true], [true, false]} := by
  ext π
  rw [mem_orders, Finset.mem_insert, Finset.mem_singleton]
  constructor
  · intro h
    have hlen : π.length = 2 := h.length_eq
    match π, hlen with
    | [a, b], _ =>
      have ha : a ∈ [false, true] := h.subset (List.mem_cons_self a [b])
      have hb : b ∈ [false, true] := h.subset (List.mem_cons_of_mem a (List.mem_cons_self b []))
      have hn : [a, b].Nodup := h.nodup_iff.2 (by decide)
      revert ha hb hn
      cases a <;> cases b <;> simp
  · rintro (rfl | rfl)
    · exact List.Perm.refl _
    · exact List.Perm.swap _ _ _

/-- **The bound has one side.** On the past `[false, true]` followed by `true` the fussy reader loses
nothing; shuffled, it loses half a bit on average (its loss is `log 2` in one of the two orders);
yet a reader of the image that says what the fussy reader says of the sorted past loses nothing
there either. A rise under shuffling is a bound on what order is worth, and not a measurement of it. -/
theorem shuffled_loss_can_overstate :
    -Real.log (fussy [false, true] true) = 0 ∧
    (∑ π in orders [false, true], -Real.log (fussy π true)) / (orders [false, true]).card
      = Real.log 2 / 2 ∧
    ∃ g : (Bool → ℝ) → Bool → ℝ,
      -Real.log (g (superposed (([false, true] : List Bool) : Multiset Bool)) true) = 0 := by
  refine ⟨by simp [fussy], ?_, ?_⟩
  · rw [orders_false_true]
    have hne : ([false, true] : List Bool) ≠ [true, false] := by decide
    rw [Finset.sum_pair hne, Finset.card_pair hne]
    have h1 : fussy [false, true] true = 1 := by simp [fussy]
    have h2 : fussy [true, false] true = 1 / 2 := by simp [fussy]
    rw [h1, h2, Real.log_one, one_div, Real.log_inv]
    push_cast
    ring
  · obtain ⟨g, hg⟩ := exists_bag_reader_equal_on_sorted fussy
    refine ⟨g, ?_⟩
    rw [← hg [false, true] true (by decide)]
    simp [fussy]

end Example

end IlmTheory.Shuffle
