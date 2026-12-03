import Mathlib
import IlmTheory.Shuffle

/-!
# A reader that cannot see a group of rearrangements

`IlmTheory.Shuffle` treats one kind of rearrangement of a past: every order of its signs. A test may
destroy less. It may move whole runs of signs and leave each run as it stood, or leave every run in
its place and reorder the signs inside it. Each is a group of rearrangements, and what a reader's loss
under such rearrangements proves is the same statement for every group.

* **The averaged reader is blind to the group** (`averaged_smul`, `averaged_of_mem_orbit`): give a
  reader the past rearranged in every way the group allows and average what it says. The result is the
  same for two pasts that the group carries into one another, so it reads only what the group leaves
  of the past: its orbit. It is a prediction (`averaged_sum`), and it is the reader itself where the
  reader could not see the rearrangements (`averaged_of_blind`).
* **What a rearranged past certifies** (`loss_of_averaged_le`,
  `exists_blind_reader_within_mean_loss`, `blind_reader_expected_loss_le`): for any reader whatever
  there is a reader blind to the group whose loss on every case is at most the first reader's mean
  loss over the group's rearrangements of the past. With the group of all orders of whole runs this
  bounds the best reader of a bag of runs; with the group that reorders inside runs, the best reader
  of a sequence of bags.
* **Fewer rearrangements, more left to read** (`blind_to_subgroup`, `bound_for_larger_group`): a
  reader blind to a group is blind to every part of it, so whatever bounds the loss of every reader
  blind to the smaller group bounds every reader blind to the larger. Whole runs of sixteen in any
  order allow fewer rearrangements than whole runs of eight cut at the same places: the best reader of
  a bag of longer runs loses no more.
* **A few rearrangements averaged** (`mean_of_sampled`, `loss_of_averaged_le_mean_sampled_loss`): a
  test averages the reader over a handful of rearrangements drawn at random and not over all. The mean
  of such an average over the draws is the full average, so the loss of the full average is at most
  the mean loss of the sampled one: averaging a few orders still gives, on average, an upper bound.
-/

namespace IlmTheory.Orbit

open IlmTheory.Shuffle

section Group

variable {G : Type*} [Group G] [Fintype G] {X : Type*} [MulAction G X] {Y : Type*}

/-- A reader `r` of a past `x`, averaged over the rearrangements `g • x` of a group. -/
noncomputable def averaged (G : Type*) [Group G] [Fintype G] {X : Type*} [MulAction G X] {Y : Type*}
    (r : X → Y → ℝ) (x : X) (y : Y) : ℝ :=
  (∑ g : G, r (g • x) y) / Fintype.card G

theorem card_pos (G : Type*) [Group G] [Fintype G] : (0 : ℝ) < Fintype.card G := by
  exact_mod_cast Fintype.card_pos_iff.2 ⟨(1 : G)⟩

/-- **The averaged reader cannot see the rearrangements.** -/
theorem averaged_smul (r : X → Y → ℝ) (h : G) (x : X) (y : Y) :
    averaged G r (h • x) y = averaged G r x y := by
  unfold averaged
  congr 1
  exact Fintype.sum_equiv (Equiv.mulRight h) _ _ fun g => by simp [mul_smul]

/-- It reads only the orbit of the past: two pasts that the group carries into one another get the
same prediction. -/
theorem averaged_of_mem_orbit (r : X → Y → ℝ) {x x' : X} (h : x' ∈ MulAction.orbit G x) (y : Y) :
    averaged G r x' y = averaged G r x y := by
  obtain ⟨g, rfl⟩ := MulAction.mem_orbit_iff.1 h
  exact averaged_smul r g x y

/-- The averaged reader gives a prediction: it sums to one. -/
theorem averaged_sum [Fintype Y] (r : X → Y → ℝ) (x : X) (hr : ∀ x, ∑ y, r x y = 1) :
    ∑ y, averaged G r x y = 1 := by
  unfold averaged
  rw [← Finset.sum_div, Finset.sum_comm]
  simp only [hr, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  exact div_self (card_pos G).ne'

/-- A reader that could not see the rearrangements is its own average. -/
theorem averaged_of_blind (r : X → Y → ℝ) (hr : ∀ (g : G) x, r (g • x) = r x) (x : X) (y : Y) :
    averaged G r x y = r x y := by
  unfold averaged
  simp only [hr, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [(card_pos G).ne']

/-- **The averaged reader loses no more than the reader does on a rearranged past**: its loss on an
answer is at most the mean, over the group, of the reader's loss on the rearranged past. -/
theorem loss_of_averaged_le (r : X → Y → ℝ) (x : X) (y : Y) (hr : ∀ g : G, 0 < r (g • x) y) :
    -Real.log (averaged G r x y) ≤ (∑ g : G, -Real.log (r (g • x) y)) / Fintype.card G := by
  have h := loss_of_mean_le_mean_loss (fun _ : G => 1 / (Fintype.card G : ℝ))
    (fun g y => r (g • x) y)
    (by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp [(card_pos G).ne'])
    (fun _ => by have := card_pos G; positivity) y hr
  have e1 : meanPrediction (fun _ : G => 1 / (Fintype.card G : ℝ)) (fun g y => r (g • x) y) y
      = averaged G r x y := by
    unfold meanPrediction averaged
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun g _ => by ring
  have e2 : ∑ g : G, 1 / (Fintype.card G : ℝ) * -Real.log (r (g • x) y)
      = (∑ g : G, -Real.log (r (g • x) y)) / Fintype.card G := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun g _ => by ring
  rw [e1, e2] at h
  exact h

/-- **What a rearranged past certifies.** For any reader there is a reader that cannot see the
group's rearrangements, a prediction for every past, whose loss on every case is at most the first
reader's mean loss over the rearrangements of the past. -/
theorem exists_blind_reader_within_mean_loss [Fintype Y] (r : X → Y → ℝ)
    (hsum : ∀ x, ∑ y, r x y = 1) (hpos : ∀ x y, 0 < r x y) :
    ∃ r' : X → Y → ℝ, (∀ (g : G) x, r' (g • x) = r' x) ∧ (∀ x, ∑ y, r' x y = 1) ∧
      ∀ x y, -Real.log (r' x y) ≤ (∑ g : G, -Real.log (r (g • x) y)) / Fintype.card G :=
  ⟨averaged G r, fun g x => funext fun y => averaged_smul r g x y, fun x => averaged_sum r x hsum,
    fun x y => loss_of_averaged_le r x y fun _ => hpos _ y⟩

/-- The same over any weighted set of cases: the mean loss of that blind reader is at most the mean
loss of the first reader with the pasts rearranged. -/
theorem blind_reader_expected_loss_le {K : Type*} [Fintype K] [Fintype Y] (r : X → Y → ℝ)
    (hsum : ∀ x, ∑ y, r x y = 1) (hpos : ∀ x y, 0 < r x y) :
    ∃ r' : X → Y → ℝ, (∀ (g : G) x, r' (g • x) = r' x) ∧ (∀ x, ∑ y, r' x y = 1) ∧
      ∀ (ρ : K → ℝ) (past : K → X) (next : K → Y), (∀ k, 0 ≤ ρ k) →
        ∑ k, ρ k * -Real.log (r' (past k) (next k))
          ≤ ∑ k, ρ k * ((∑ g : G, -Real.log (r (g • past k) (next k))) / Fintype.card G) := by
  obtain ⟨r', h1, h2, h3⟩ := exists_blind_reader_within_mean_loss (G := G) r hsum hpos
  exact ⟨r', h1, h2, fun ρ past next hρ => Finset.sum_le_sum fun k _ =>
    mul_le_mul_of_nonneg_left (h3 (past k) (next k)) (hρ k)⟩

omit [Fintype G] in
/-- A reader blind to a group of rearrangements is blind to every part of it. -/
theorem blind_to_subgroup (H : Subgroup G) (r : X → Y → ℝ) (hr : ∀ (g : G) x, r (g • x) = r x) :
    ∀ (h : H) x, r (h • x) = r x := fun h x => by
  rw [Subgroup.smul_def]
  exact hr h x

omit [Fintype G] in
/-- **Fewer rearrangements, more left to read.** Whatever bounds from below a quantity of every
reader blind to a part of the group bounds it for every reader blind to the whole group: the best
reader of what the smaller group leaves loses no more than the best reader of what the larger
leaves. -/
theorem bound_for_larger_group (H : Subgroup G) (L : (X → Y → ℝ) → ℝ) (b : ℝ)
    (hb : ∀ r, (∀ (h : H) x, r (h • x) = r x) → b ≤ L r) :
    ∀ r, (∀ (g : G) x, r (g • x) = r x) → b ≤ L r :=
  fun r hr => hb r (blind_to_subgroup H r hr)

end Group

section Sampled

variable {G : Type*} [Group G] [Fintype G] {X : Type*} [MulAction G X] {Y : Type*}
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- A reader averaged over a few rearrangements `ω i`, one for each draw `i`. -/
noncomputable def sampled (r : X → Y → ℝ) (ω : ι → G) (x : X) (y : Y) : ℝ :=
  (∑ i, r (ω i • x) y) / Fintype.card ι

omit [Group G] in
/-- Summed over all ways of making the draws, what one draw contributes is the sum over the group,
as many times as the other draws can be made. -/
theorem sum_eval (i : ι) (f : G → ℝ) :
    ∑ ω : ι → G, f (ω i) = (Fintype.card ({j // j ≠ i} → G) : ℝ) * ∑ g, f g := by
  rw [← (Equiv.funSplitAt i G).symm.sum_comp, Fintype.sum_prod_type]
  simp [Equiv.funSplitAt, Equiv.piSplitAt, Finset.mul_sum]

omit [Group G] in
theorem card_draws (i : ι) :
    (Fintype.card (ι → G) : ℝ) = Fintype.card G * Fintype.card ({j // j ≠ i} → G) := by
  rw [Fintype.card_congr (Equiv.funSplitAt i G), Fintype.card_prod]
  push_cast
  ring

/-- **The mean of the sampled reader over the draws is the reader averaged over the whole group.** -/
theorem mean_of_sampled [Nonempty ι] (r : X → Y → ℝ) (x : X) (y : Y) :
    (∑ ω : ι → G, sampled r ω x y) / Fintype.card (ι → G) = averaged G r x y := by
  unfold sampled averaged
  rw [← Finset.sum_div, Finset.sum_comm]
  have e : ∀ i ∈ (Finset.univ : Finset ι), ∑ ω : ι → G, r (ω i • x) y
      = (Fintype.card (ι → G) : ℝ) / Fintype.card G * ∑ g : G, r (g • x) y := fun i _ => by
    rw [sum_eval i (fun g => r (g • x) y), card_draws (G := G) i]
    field_simp
  rw [Finset.sum_congr rfl e, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- **A few rearrangements averaged still give an upper bound, on average.** The loss of the reader
averaged over the whole group is at most the mean, over the draws, of the loss of the reader averaged
over the rearrangements drawn. -/
theorem loss_of_averaged_le_mean_sampled_loss [Nonempty ι] (r : X → Y → ℝ) (x : X) (y : Y)
    (hr : ∀ g : G, 0 < r (g • x) y) :
    -Real.log (averaged G r x y)
      ≤ (∑ ω : ι → G, -Real.log (sampled r ω x y)) / Fintype.card (ι → G) := by
  have hk : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have h := loss_of_mean_le_mean_loss (fun _ : ι → G => 1 / (Fintype.card (ι → G) : ℝ))
    (fun ω y => sampled r ω x y)
    (by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp)
    (fun _ => by positivity) y
    (fun ω => div_pos (Finset.sum_pos (fun i _ => hr (ω i)) Finset.univ_nonempty) hk)
  have e1 : meanPrediction (fun _ : ι → G => 1 / (Fintype.card (ι → G) : ℝ))
      (fun ω y => sampled r ω x y) y = averaged G r x y := by
    rw [← mean_of_sampled (ι := ι) r x y]
    unfold meanPrediction
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun ω _ => by ring
  have e2 : ∑ ω : ι → G, 1 / (Fintype.card (ι → G) : ℝ) * -Real.log (sampled r ω x y)
      = (∑ ω : ι → G, -Real.log (sampled r ω x y)) / Fintype.card (ι → G) := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun ω _ => by ring
  rw [e1, e2] at h
  exact h

end Sampled

end IlmTheory.Orbit
