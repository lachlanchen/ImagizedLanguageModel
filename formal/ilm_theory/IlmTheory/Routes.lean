import Mathlib

/-!
# Routes to a participant: what the likelihood of the endpoint teaches a router

A question from the workstation (3 December 2026). A reader finds the participant of a verb by one of several
routes: reading the verb directly, or taking the subject of a verb that governs it. A router weighs the routes.
It is to be trained on the likelihood of the participant the routes arrive at, not on labelled routes. Several
routes may arrive at the same participant, and the labels are incomplete: an understood participant is often
marked absent. When can this training identify the right endpoint?

1. The likelihood sees a router only through the weight it gives each endpoint (`marginal_through_endpoints`).
   Routers with the same weight on every endpoint are the same to it (`same_endpoint_mass_same_marginal`), so
   routes with a common endpoint cannot be told apart (`routes_not_identified`); the weights of the endpoints are
   identified (`endpoint_mass_identified`). The decision has to be taken on endpoints: the heaviest route can
   end at the wrong participant while the routes together favour the right one (`top_route_can_mislead`).

2. A page teaches the router only where routes disagree about the participant observed: the push on a route is
   its share times how far its chance of that participant stands above the router's own
   (`gradient_is_share_times_excess`), zero exactly when the two are equal (`route_gradient_zero_iff`), and
   the likelihood does not depend on the router at all where every route agrees (`agreeing_routes_no_signal`).

3. Labels kept with chance `c` and otherwise marked absent scale the chance of every named participant by `c`
   and raise the chance of "absent" (`observed_sums_to_one`, `blank_inflated`). The order among named
   participants is unchanged (`named_order_kept`): the right endpoint among named participants is identified
   whatever `c` is. Whether there is a participant at all is not: the plain rule follows a link only above
   `1 / (2c)` (`plain_rule_threshold`), never when half the labels are missing
   (`half_missing_never_follows`); the rule that compares with `c / 2` is right (`corrected_rule`,
   `corrected_beats_blank`). And `c` cannot be read off the labels (`kept_share_not_identified`): it needs
   contexts in which a participant is known to exist (`mean_score_on_sure_links`), and where that knowledge is
   only partly true the estimate is too small (`mean_score_le_kept_share`).
-/

namespace IlmTheory.Routes

open Finset BigOperators

section Endpoints

variable {R C Y : Type*} [Fintype R] [Fintype C] [DecidableEq C] [Fintype Y]

/-- The weight a router gives an endpoint: the summed weight of the routes that end there. -/
def endpointMass (w : R → ℝ) (e : R → C) (c : C) : ℝ := ∑ r, if e r = c then w r else 0

/-- The chance a router gives participant `y` when route `r` gives it chance `q r y`. -/
def marginal (w : R → ℝ) (q : R → Y → ℝ) (y : Y) : ℝ := ∑ r, w r * q r y

omit [Fintype Y] in
/-- If what a route says of the participant depends only on where the route ends, the router enters the
likelihood only through the weights of the endpoints. -/
theorem marginal_through_endpoints (w : R → ℝ) (e : R → C) (g : C → Y → ℝ) (y : Y) :
    marginal w (fun r => g (e r)) y = ∑ c, endpointMass w e c * g c y := by
  unfold marginal endpointMass
  simp_rw [Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun r _ => ?_)
  simp

omit [Fintype Y] in
/-- Two routers with the same weight on every endpoint give every participant the same chance: no likelihood of
participants can tell them apart. -/
theorem same_endpoint_mass_same_marginal (w w' : R → ℝ) (e : R → C) (g : C → Y → ℝ)
    (h : ∀ c, endpointMass w e c = endpointMass w' e c) (y : Y) :
    marginal w (fun r => g (e r)) y = marginal w' (fun r => g (e r)) y := by
  rw [marginal_through_endpoints, marginal_through_endpoints]
  exact Finset.sum_congr rfl (fun c _ => by rw [h c])

omit [Fintype C] in
/-- When each route names one participant, the chance of a participant is the weight of the routes naming it. -/
theorem marginal_point_endpoints (w : R → ℝ) (e : R → C) (c : C) :
    marginal w (fun r c' => if e r = c' then (1 : ℝ) else 0) c = endpointMass w e c := by
  unfold marginal endpointMass
  refine Finset.sum_congr rfl (fun r _ => ?_)
  by_cases h : e r = c <;> simp [h]

omit [Fintype C] in
/-- So the weights of the endpoints are identified by the chances of the participants. -/
theorem endpoint_mass_identified (w w' : R → ℝ) (e : R → C)
    (h : ∀ c, marginal w (fun r c' => if e r = c' then (1 : ℝ) else 0) c
      = marginal w' (fun r c' => if e r = c' then (1 : ℝ) else 0) c) (c : C) :
    endpointMass w e c = endpointMass w' e c := by
  rw [← marginal_point_endpoints, ← marginal_point_endpoints]
  exact h c

omit [Fintype C] in
/-- The endpoint of a route has at least that route's weight. -/
theorem route_le_endpoint_mass (w : R → ℝ) (hw : ∀ r, 0 ≤ w r) (e : R → C) (r : R) :
    w r ≤ endpointMass w e (e r) := by
  unfold endpointMass
  have h := Finset.single_le_sum (f := fun s => if e s = e r then w s else 0)
    (fun s _ => by
      dsimp only
      split_ifs
      · exact hw s
      · exact le_refl 0) (Finset.mem_univ r)
  simpa using h

/-- The routes themselves are not identified: two different routers, the same weight on every endpoint. -/
theorem routes_not_identified :
    ∃ (w w' : Fin 3 → ℝ) (e : Fin 3 → Fin 2), w ≠ w' ∧ ∀ c, endpointMass w e c = endpointMass w' e c := by
  refine ⟨![2 / 5, 3 / 10, 3 / 10], ![2 / 5, 3 / 5, 0], ![0, 1, 1], ?_, ?_⟩
  · intro h
    have h2 := congrFun h 2
    norm_num [Matrix.cons_val_two] at h2
  · intro c
    fin_cases c <;> first
      | (simp [endpointMass, Fin.sum_univ_three]; done)
      | (simp [endpointMass, Fin.sum_univ_three]; norm_num)

/-- The heaviest route can end at the wrong participant: here it carries two fifths and ends at participant 0,
while the two routes that end at participant 1 carry three fifths together. -/
theorem top_route_can_mislead :
    ∃ (w : Fin 3 → ℝ) (e : Fin 3 → Fin 2), (∀ r, 0 ≤ w r) ∧ ∑ r, w r = 1 ∧ (∀ r, w r ≤ w 0) ∧
      endpointMass w e (e 0) < endpointMass w e 1 := by
  refine ⟨![2 / 5, 3 / 10, 3 / 10], ![0, 1, 1], ?_, ?_, ?_, ?_⟩
  · intro r
    fin_cases r <;> simp <;> norm_num
  · simp [Fin.sum_univ_three]
    norm_num
  · intro r
    fin_cases r <;> simp <;> norm_num
  · simp [endpointMass, Fin.sum_univ_three]
    norm_num

omit [Fintype C] [DecidableEq C] [Fintype Y] in
/-- Where every route gives the observed participant the same chance, the likelihood does not depend on the
router: such a page teaches it nothing. -/
theorem agreeing_routes_no_signal (w : R → ℝ) (hw : ∑ r, w r = 1) (q : R → Y → ℝ) (y : Y) (a : ℝ)
    (h : ∀ r, q r y = a) : marginal w q y = a := by
  unfold marginal
  simp_rw [h, ← Finset.sum_mul, hw, one_mul]

end Endpoints

section Signal

/-- The push on a route's score (see `IlmTheory.Binding.route_score_derivative`: `a` is the route's chance of the
participant observed, `b` what the other routes give it, `c` the other routes' weight) is the route's share times
how far its chance of the participant stands above the router's own, relative to the router's own. -/
theorem gradient_is_share_times_excess {a b c : ℝ} (hc : 0 < c) (t : ℝ) (hpos : 0 < a * Real.exp t + b) :
    a * Real.exp t / (a * Real.exp t + b) - Real.exp t / (Real.exp t + c)
      = Real.exp t / (Real.exp t + c)
        * ((a - (a * Real.exp t + b) / (Real.exp t + c)) / ((a * Real.exp t + b) / (Real.exp t + c))) := by
  have he := Real.exp_pos t
  have h1 : a * Real.exp t + b ≠ 0 := hpos.ne'
  have h2 : Real.exp t + c ≠ 0 := (add_pos he hc).ne'
  field_simp
  ring

/-- It is zero exactly when the route gives the participant what the other routes give it on average: a route
is neither pushed up nor down by a page on which it agrees with the rest. -/
theorem route_gradient_zero_iff {a b c : ℝ} (hc : 0 < c) (t : ℝ) (hpos : 0 < a * Real.exp t + b) :
    a * Real.exp t / (a * Real.exp t + b) - Real.exp t / (Real.exp t + c) = 0 ↔ a * c = b := by
  have he := Real.exp_pos t
  have h2 : Real.exp t + c ≠ 0 := (add_pos he hc).ne'
  rw [sub_eq_zero, div_eq_div_iff hpos.ne' h2]
  constructor
  · intro h
    have h3 : Real.exp t * (a * c - b) = 0 := by linarith [h]
    rcases mul_eq_zero.1 h3 with h4 | h4
    · exact absurd h4 he.ne'
    · linarith
  · intro h
    rw [← h]
    ring

end Signal

section KeptLabels

/-- Labels kept with chance `c` keep the order of the chances. -/
theorem kept_labels_keep_order {c : ℝ} (hc : 0 < c) (p₁ p₂ : ℝ) : c * p₁ < c * p₂ ↔ p₁ < p₂ :=
  mul_lt_mul_left hc

/-- With a share `c` of the links labelled, the plain rule (follow the link when it is likelier than not among
the labels) follows only links whose true chance is above `1 / (2c)`. -/
theorem plain_rule_threshold {c : ℝ} (hc : 0 < c) (p : ℝ) : 1 - c * p < c * p ↔ 1 / (2 * c) < p := by
  rw [div_lt_iff (by positivity)]
  constructor <;> intro h <;> linarith

/-- When half the links or more are unlabelled, the plain rule follows no link, however sure. -/
theorem half_missing_never_follows {c p : ℝ} (hc0 : 0 ≤ c) (hc : c ≤ 1 / 2) (hp : p ≤ 1) :
    ¬ (1 - c * p < c * p) := by
  intro h
  have : c * p ≤ c * 1 := mul_le_mul_of_nonneg_left hp hc0
  linarith

/-- The rule that compares with half the kept share follows exactly the links likelier than not. -/
theorem corrected_rule {c : ℝ} (hc : 0 < c) (p : ℝ) : c / 2 < c * p ↔ 1 / 2 < p := by
  constructor <;> intro h
  · by_contra hn
    push_neg at hn
    have : c * p ≤ c * (1 / 2) := mul_le_mul_of_nonneg_left hn hc.le
    linarith
  · have : c * (1 / 2) < c * p := mul_lt_mul_of_pos_left h hc
    linarith

/-- The share of labels kept is not identified by the labels: sure links of which half are labelled, and links
that hold half the time and are all labelled, look the same; the first should be followed and the second need not. -/
theorem kept_share_not_identified :
    ∃ p c p' c' : ℝ, 0 < c ∧ c ≤ 1 ∧ 0 < c' ∧ c' ≤ 1 ∧ 0 ≤ p ∧ p ≤ 1 ∧ 0 ≤ p' ∧ p' ≤ 1 ∧
      c * p = c' * p' ∧ 1 / 2 < p ∧ ¬ (1 / 2 < p') :=
  ⟨1, 1 / 2, 1 / 2, 1, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num,
    by norm_num, by norm_num, by norm_num, by norm_num⟩

variable {X : Type*}

/-- On contexts in which the link is sure, the mean labelled rate is the share of labels kept. -/
theorem mean_score_on_sure_links (A : Finset X) (hA : A.Nonempty) (p : X → ℝ) (c : ℝ) (h : ∀ x ∈ A, p x = 1) :
    (∑ x ∈ A, c * p x) / A.card = c := by
  have hcard : (A.card : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hA.card_pos.ne'
  rw [Finset.sum_congr rfl (fun x hx => by rw [h x hx, mul_one]), Finset.sum_const, nsmul_eq_mul]
  field_simp

/-- Where the link is only likely, the mean labelled rate is below the share kept: the estimate errs towards
following too many links. -/
theorem mean_score_le_kept_share (A : Finset X) (hA : A.Nonempty) (p : X → ℝ) {c : ℝ} (hc : 0 ≤ c)
    (h : ∀ x ∈ A, p x ≤ 1) : (∑ x ∈ A, c * p x) / A.card ≤ c := by
  have hcard : (0 : ℝ) < A.card := Nat.cast_pos.2 hA.card_pos
  rw [div_le_iff₀ hcard]
  calc ∑ x ∈ A, c * p x ≤ ∑ _x ∈ A, c :=
        Finset.sum_le_sum (fun x hx => by simpa using mul_le_mul_of_nonneg_left (h x hx) hc)
    _ = c * A.card := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]

end KeptLabels

section Named

variable {Y : Type*} [Fintype Y] [DecidableEq Y]

/-- What the labels show when the true chances are `q`, a named participant's label is kept with chance `c`, and
a label not kept reads "absent" (`y₀`). -/
def observed (q : Y → ℝ) (c : ℝ) (y₀ : Y) (y : Y) : ℝ :=
  if y = y₀ then q y₀ + (1 - c) * (1 - q y₀) else c * q y

/-- The observed chances are chances. -/
theorem observed_sums_to_one (q : Y → ℝ) (c : ℝ) (y₀ : Y) (hq : ∑ y, q y = 1) :
    ∑ y, observed q c y₀ y = 1 := by
  have hsplit : ∀ f : Y → ℝ, ∑ y, f y = f y₀ + ∑ y ∈ Finset.univ.erase y₀, f y :=
    fun f => (Finset.add_sum_erase Finset.univ f (Finset.mem_univ y₀)).symm
  have hrest : ∑ y ∈ Finset.univ.erase y₀, observed q c y₀ y = c * ∑ y ∈ Finset.univ.erase y₀, q y := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun y hy => ?_)
    simp [observed, Finset.ne_of_mem_erase hy]
  have hq' : ∑ y ∈ Finset.univ.erase y₀, q y = 1 - q y₀ := by
    have := hsplit q
    linarith
  rw [hsplit, hrest, hq']
  simp only [observed, if_true]
  ring

omit [Fintype Y] in
/-- Among named participants the labels keep the order of the true chances, whatever share of them is kept:
the right endpoint among named participants is identified without knowing that share. -/
theorem named_order_kept (q : Y → ℝ) {c : ℝ} (hc : 0 < c) (y₀ : Y) {y y' : Y} (hy : y ≠ y₀) (hy' : y' ≠ y₀) :
    observed q c y₀ y < observed q c y₀ y' ↔ q y < q y' := by
  simp only [observed, if_neg hy, if_neg hy']
  exact mul_lt_mul_left hc

omit [Fintype Y] in
/-- "Absent" is inflated by the labels not kept. -/
theorem blank_inflated (q : Y → ℝ) {c : ℝ} (hc : c < 1) (y₀ : Y) (h : q y₀ < 1) : q y₀ < observed q c y₀ y₀ := by
  simp only [observed, if_true]
  nlinarith

omit [Fintype Y] in
/-- With the kept share known, the comparison of a named participant with "absent" is recovered: take the
unkept share off the observed chance of "absent" before comparing. -/
theorem corrected_beats_blank (q : Y → ℝ) {c : ℝ} (hc : 0 < c) (y₀ : Y) {y : Y} (hy : y ≠ y₀) :
    observed q c y₀ y₀ - (1 - c) < observed q c y₀ y ↔ q y₀ < q y := by
  simp only [observed, if_true, if_neg hy]
  have h : q y₀ + (1 - c) * (1 - q y₀) - (1 - c) = c * q y₀ := by ring
  rw [h]
  exact mul_lt_mul_left hc

end Named

end IlmTheory.Routes
