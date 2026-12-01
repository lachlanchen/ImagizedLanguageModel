/-
Layers of signs, and meaning as a superposition.

A text is a row of glyphs. A sign at one layer is a group of signs of the layer
below: a word is a group of letters, a character a group of parts, a page a group of
words. Each layer keeps its own memory, counted in its own units, and its own meaning
images. These are the facts that make the layers one model.

* A model of words is a model of letters: the letter probabilities it implies
  multiply to the probability of the word, so both are measured in the same bits.
* Two routes to a word (as a known word; letter by letter) can be joined. The joined
  model is never more than `log (1 / a)` worse than the better route on any word, and
  it is again a model of letters: each letter is predicted by the two routes in
  proportion to how well each has predicted the word so far.
* Meaning images superpose. Tilting a prediction by one image and then by another is
  tilting once by their sum, in either order; the image of a page is the sum of the
  images of its signs, in any order; and a constant added to an image changes nothing.
* A layer whose signs say nothing about what follows has a flat image, and its tilt
  changes nothing. The average fit of the sign that does follow is the mutual
  information between a sign and what stood before it, which is never negative.
-/
import IlmTheory.Tilt
import Mathlib.Data.List.Perm
import Mathlib.Algebra.BigOperators.Group.List
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

open Finset Real

namespace IlmTheory.Layers

/-! ### A model of words is a model of letters -/

/-- **The letters of a word multiply to the word.** Let `m k` be the probability, under
a model of words, of all words that begin with the first `k` letters of this one (so
`m 0` is everything and `m n` the word itself, its closing gap included). The letter
probabilities the model implies, `m (k + 1) / m k`, multiply to `m n / m 0`. -/
theorem letters_multiply_to_the_word (m : ℕ → ℝ) (n : ℕ) (hm : ∀ k, k ≤ n → m k ≠ 0) :
    ∏ k in Finset.range n, m (k + 1) / m k = m n / m 0 := by
  induction n with
  | zero => simp [div_self (hm 0 le_rfl)]
  | succ n ih =>
    rw [Finset.prod_range_succ, ih (fun k hk => hm k (Nat.le_succ_of_le hk))]
    have h := hm n (Nat.le_succ n)
    have h0 := hm 0 (Nat.zero_le _)
    field_simp
    ring

/-- **The same bits at either layer.** The letters' surprisals add up to the word's. -/
theorem letter_bits_add_to_word_bits (m : ℕ → ℝ) (n : ℕ) (hm : ∀ k, k ≤ n → 0 < m k) :
    ∑ k in Finset.range n, -Real.log (m (k + 1) / m k) = -Real.log (m n / m 0) := by
  rw [← letters_multiply_to_the_word m n (fun k hk => (hm k hk).ne'), Finset.sum_neg_distrib,
    Real.log_prod]
  intro k hk
  have hk' : k < n := Finset.mem_range.mp hk
  exact (div_pos (hm (k + 1) hk') (hm k hk'.le)).ne'

/-- The letter probabilities a word model implies after a beginning sum to one,
when every word that begins with it goes on with some next letter (the closing gap
counts as a letter). -/
theorem implied_letters_sum_to_one {α : Type*} [Fintype α] (mass : List α → ℝ) (pre : List α)
    (hpre : mass pre ≠ 0) (hsplit : mass pre = ∑ c, mass (pre ++ [c])) :
    ∑ c, mass (pre ++ [c]) / mass pre = 1 := by
  rw [← Finset.sum_div, ← hsplit, div_self hpre]

/-! ### Two routes to a word -/

/-- **Joined, never much worse than the letter route.** `pw`, `pl`: the probability
of the word by the word route and by the letter route; `a`: the share given to the
letter route. A word the word route does not know (`pw = 0`) costs `log (1 / a)` more
than spelling it. -/
theorem joined_within_letters {a pw pl : ℝ} (ha0 : 0 < a) (ha1 : a ≤ 1) (hw : 0 ≤ pw) (hl : 0 < pl) :
    -Real.log ((1 - a) * pw + a * pl) ≤ -Real.log pl + Real.log (1 / a) := by
  have h1 : a * pl ≤ (1 - a) * pw + a * pl := by nlinarith
  have h2 := Real.log_le_log (mul_pos ha0 hl) h1
  rw [Real.log_mul ha0.ne' hl.ne'] at h2
  rw [one_div, Real.log_inv]
  linarith

/-- **Joined, never much worse than the word route.** -/
theorem joined_within_words {a pw pl : ℝ} (ha0 : 0 ≤ a) (ha1 : a < 1) (hw : 0 < pw) (hl : 0 ≤ pl) :
    -Real.log ((1 - a) * pw + a * pl) ≤ -Real.log pw + Real.log (1 / (1 - a)) := by
  have h0 : 0 < 1 - a := by linarith
  have h1 : (1 - a) * pw ≤ (1 - a) * pw + a * pl := by nlinarith
  have h2 := Real.log_le_log (mul_pos h0 hw) h1
  rw [Real.log_mul h0.ne' hw.ne'] at h2
  rw [one_div, Real.log_inv]
  linarith

/-- **The joined model is a model of letters.** With `A`, `B` the probabilities the two
routes gave to the word so far and `A'`, `B'` those with one more letter, the joined
model's probability of that letter is the two routes' own predictions of it, weighted
by how much of the joined probability so far each route holds. -/
theorem joined_letter_by_letter {a A A' B B' : ℝ} (hA : 0 < A) (hB : 0 < B) (ha0 : 0 < a)
    (ha1 : a < 1) :
    ((1 - a) * A' + a * B') / ((1 - a) * A + a * B)
      = (1 - a) * A / ((1 - a) * A + a * B) * (A' / A) + a * B / ((1 - a) * A + a * B) * (B' / B) := by
  have h0 : 0 < 1 - a := by linarith
  have hden : (1 - a) * A + a * B ≠ 0 := by positivity
  field_simp [hden]
  ring

/-- The weights of the two routes are shares: they add up to one. -/
theorem route_shares_add_to_one {a A B : ℝ} (hden : (1 - a) * A + a * B ≠ 0) :
    (1 - a) * A / ((1 - a) * A + a * B) + a * B / ((1 - a) * A + a * B) = 1 := by
  rw [← add_div, div_self hden]

/-! ### Meaning images superpose -/

variable {Y : Type*} [Fintype Y]

/-- **Two images, one tilt.** Tilting a prediction by the fit to one meaning image and
then by the fit to another is tilting once by the sum of the fits: evidence from two
layers adds in the exponent. -/
theorem tilts_superpose (q₀ r₁ r₂ : Y → ℝ) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) :
    tilt (tilt q₀ r₁) r₂ = tilt q₀ (fun y => r₁ y + r₂ y) := by
  have hZ : 0 < partition q₀ r₁ := partition_pos q₀ r₁ hq hq1
  have hZ2 : 0 < partition q₀ (fun y => r₁ y + r₂ y) := partition_pos q₀ _ hq hq1
  have hsum : partition (tilt q₀ r₁) r₂ = partition q₀ (fun y => r₁ y + r₂ y) / partition q₀ r₁ := by
    show ∑ y, tilt q₀ r₁ y * Real.exp (r₂ y) = (∑ y, q₀ y * Real.exp (r₁ y + r₂ y)) / partition q₀ r₁
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    show q₀ y * Real.exp (r₁ y) / partition q₀ r₁ * Real.exp (r₂ y) = _
    rw [Real.exp_add]
    ring
  funext y
  show tilt q₀ r₁ y * Real.exp (r₂ y) / partition (tilt q₀ r₁) r₂
      = q₀ y * Real.exp (r₁ y + r₂ y) / partition q₀ (fun y => r₁ y + r₂ y)
  rw [hsum]
  show q₀ y * Real.exp (r₁ y) / partition q₀ r₁ * Real.exp (r₂ y)
      / (partition q₀ (fun y => r₁ y + r₂ y) / partition q₀ r₁) = _
  rw [Real.exp_add]
  field_simp
  ring

/-- **The order of the layers does not matter.** -/
theorem tilts_in_either_order (q₀ r₁ r₂ : Y → ℝ) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) :
    tilt (tilt q₀ r₁) r₂ = tilt (tilt q₀ r₂) r₁ := by
  have h : (fun y => r₁ y + r₂ y) = (fun y => r₂ y + r₁ y) := by
    funext y
    ring
  rw [tilts_superpose q₀ r₁ r₂ hq hq1, tilts_superpose q₀ r₂ r₁ hq hq1, h]

/-- **Only differences between candidates matter.** A constant added to an image
leaves the tilted prediction as it was. -/
theorem constant_changes_nothing (q₀ r : Y → ℝ) (c : ℝ) (hq : ∀ y, 0 ≤ q₀ y) (hq1 : ∑ y, q₀ y = 1) :
    tilt q₀ (fun y => r y + c) = tilt q₀ r := by
  have hZ : 0 < partition q₀ r := partition_pos q₀ r hq hq1
  have hpart : partition q₀ (fun y => r y + c) = partition q₀ r * Real.exp c := by
    show ∑ y, q₀ y * Real.exp (r y + c) = (∑ y, q₀ y * Real.exp (r y)) * Real.exp c
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    rw [Real.exp_add]
    ring
  funext y
  show q₀ y * Real.exp (r y + c) / partition q₀ (fun y => r y + c) = q₀ y * Real.exp (r y) / partition q₀ r
  rw [hpart, Real.exp_add]
  field_simp
  ring

/-- **A flat image changes nothing.** -/
theorem flat_image_changes_nothing (q₀ : Y → ℝ) (hq1 : ∑ y, q₀ y = 1) :
    tilt q₀ (fun _ => 0) = q₀ := by
  funext y
  show q₀ y * Real.exp 0 / ∑ y, q₀ y * Real.exp 0 = q₀ y
  simp [hq1]

/-- **The fit of a candidate to a page is the sum of its fits to the page's signs.**
`image u a`: the image of sign `u` at anchor `a`; `T a`: the candidate's image. -/
theorem fit_of_superposition {U A : Type*} (page : Finset U) (anchors : Finset A)
    (image : U → A → ℝ) (T : A → ℝ) :
    ∑ a in anchors, (∑ u in page, image u a) * T a = ∑ u in page, ∑ a in anchors, image u a * T a := by
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun a _ => ?_)
  rw [Finset.sum_mul]

/-- **The image of a page does not depend on the order of its signs.** -/
theorem page_image_any_order {U : Type*} (image : U → ℝ) {l₁ l₂ : List U} (h : l₁.Perm l₂) :
    (l₁.map image).sum = (l₂.map image).sum :=
  (h.map image).sum_eq

/-- Reading one more sign adds its image to the page's. -/
theorem page_image_grows_by_one {U : Type*} (image : U → ℝ) (l : List U) (u : U) :
    ((u :: l).map image).sum = image u + (l.map image).sum := by
  simp

/-! ### Where the meaning is -/

/-- **A sign that says nothing about what follows has a flat image.** If a candidate
follows a sign exactly as often as it occurs at all (`n = nh * pc`), its entry in the
sign's image, the log of the ratio, is zero. -/
theorem independent_sign_has_flat_image {n nh pc : ℝ} (hnh : 0 < nh) (hpc : 0 < pc)
    (h : n = nh * pc) : Real.log (n / (nh * pc)) = 0 := by
  rw [h, div_self (mul_pos hnh hpc).ne', Real.log_one]

variable {H C : Type*} [Fintype H] [Fintype C]

/-- **The average fit of the sign that follows is the mutual information.** With
`P h c` the share of places where sign `h` stands before and `c` follows, the mean
over those places of the image's entry `log (P h c / (P h · P c))` is the divergence
of `P` from the product of its margins: never negative. A layer has meaning to offer
exactly as far as its signs and what follows them are not independent. -/
theorem mean_fit_is_mutual_information (P : H → C → ℝ) (hP : ∀ h c, 0 ≤ P h c)
    (hP1 : ∑ hc : H × C, P hc.1 hc.2 = 1) :
    0 ≤ kl (fun hc : H × C => P hc.1 hc.2) (fun hc => (∑ c, P hc.1 c) * (∑ h, P h hc.2)) := by
  refine gibbs _ _ (fun hc => hP hc.1 hc.2)
    (fun hc => mul_nonneg (Finset.sum_nonneg fun c _ => hP hc.1 c) (Finset.sum_nonneg fun h _ => hP h hc.2))
    (fun hc hpos => ?_) hP1 ?_
  · have h1 : P hc.1 hc.2 ≤ ∑ c, P hc.1 c :=
      Finset.single_le_sum (f := fun c => P hc.1 c) (fun c _ => hP hc.1 c) (Finset.mem_univ hc.2)
    have h2 : P hc.1 hc.2 ≤ ∑ h, P h hc.2 :=
      Finset.single_le_sum (f := fun h => P h hc.2) (fun h _ => hP h hc.2) (Finset.mem_univ hc.1)
    exact mul_pos (lt_of_lt_of_le hpos h1) (lt_of_lt_of_le hpos h2)
  · have hmarg : ∑ hc : H × C, (∑ c, P hc.1 c) * (∑ h, P h hc.2)
        = (∑ h, ∑ c, P h c) * (∑ c, ∑ h, P h c) := by
      rw [Fintype.sum_prod_type, Finset.sum_mul_sum]
    have htot : ∑ h, ∑ c, P h c = 1 := by rw [← hP1, Fintype.sum_prod_type]
    have htot' : ∑ c, ∑ h, P h c = 1 := by rw [Finset.sum_comm, htot]
    rw [hmarg, htot, htot', mul_one]

/-! ### Signs without names

A learner that is given only pictures of text has to number its signs itself. These
are the facts that make the numbering harmless. -/

/-- **Counting does not depend on what the signs are called.** Renaming the signs by
any one-to-one rule leaves every count as it was. -/
theorem counts_do_not_depend_on_names {α β : Type*} [DecidableEq α] [DecidableEq β]
    (φ : α → β) (hφ : Function.Injective φ) (data : List α) (x : α) :
    (data.map φ).count (φ x) = data.count x :=
  List.count_map_of_injective data φ hφ x

/-- **Nor does what is learned from the counts.** An event is a context together with
the sign that follows it. The share of a context's occurrences at which a given sign
follows, a count of events over a count of contexts, is the same under any one-to-one
renaming of events and of contexts. A learner whose own forms correspond one to one
to the characters therefore learns exactly what a learner given the characters learns. -/
theorem estimate_does_not_depend_on_names {α β γ δ : Type*} [DecidableEq α] [DecidableEq β]
    [DecidableEq γ] [DecidableEq δ] (φ : α → β) (ψ : γ → δ) (hφ : Function.Injective φ)
    (hψ : Function.Injective ψ) (events : List α) (contexts : List γ) (x : α) (c : γ) :
    (((events.map φ).count (φ x) : ℕ) : ℝ) / (((contexts.map ψ).count (ψ c) : ℕ) : ℝ)
      = ((events.count x : ℕ) : ℝ) / ((contexts.count c : ℕ) : ℝ) := by
  rw [List.count_map_of_injective _ φ hφ, List.count_map_of_injective _ ψ hψ]

/-- **Finer signs cost no less than the characters they are.** If several of the
learner's forms are one character (`m` sends a form to its character), the character
is at least as probable as any one of its forms: read back as characters, the
learner's predictions cost no more bits than they cost on its own forms. -/
theorem finer_signs_cost_no_less {F C : Type*} [Fintype F] [DecidableEq C] (P : F → ℝ) (m : F → C)
    (hP : ∀ f, 0 ≤ P f) (f : F) (hf : 0 < P f) :
    -Real.log (∑ g in Finset.univ.filter (fun g => m g = m f), P g) ≤ -Real.log (P f) := by
  have h : P f ≤ ∑ g in Finset.univ.filter (fun g => m g = m f), P g :=
    Finset.single_le_sum (f := P) (fun g _ => hP g) (by simp)
  have := Real.log_le_log hf h
  linarith

/-! ### Reading a superposition back

Many images added into one field of fixed size, and each read back by one inner product. -/

/-- **A superposition can be read back.** Let every sign have an image of unit
length, and let the images of two different signs overlap by at most `ε`. Add the
images of the signs of a set, each with its own weight, into one field. The inner
product of the field with one sign's image returns that sign's weight, up to `ε`
times the total weight of the others. With images that do not overlap at all the
weight comes back exactly. -/
theorem superposition_reads_back {U ι : Type*} [DecidableEq U] [Fintype ι] (image : U → ι → ℝ)
    (ε : ℝ) (hunit : ∀ u, ∑ i, image u i * image u i = 1)
    (hover : ∀ u v, u ≠ v → |∑ i, image u i * image v i| ≤ ε)
    (signs : Finset U) (weight : U → ℝ) (v : U) (hv : v ∈ signs) :
    |∑ i, (∑ u in signs, weight u * image u i) * image v i - weight v|
      ≤ ε * ∑ u in signs.erase v, |weight u| := by
  have hswap : ∑ i, (∑ u in signs, weight u * image u i) * image v i
      = ∑ u in signs, weight u * ∑ i, image u i * image v i := by
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun u _ => Finset.sum_congr rfl (fun i _ => by ring))
  rw [hswap, ← Finset.add_sum_erase signs _ hv, hunit v, mul_one, add_sub_cancel_left, Finset.mul_sum]
  calc |∑ u in signs.erase v, weight u * ∑ i, image u i * image v i|
      ≤ ∑ u in signs.erase v, |weight u * ∑ i, image u i * image v i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ u in signs.erase v, ε * |weight u| := by
        refine Finset.sum_le_sum (fun u hu => ?_)
        rw [abs_mul, mul_comm]
        exact mul_le_mul_of_nonneg_right (hover u v (Finset.ne_of_mem_erase hu)) (abs_nonneg _)

/-- With images that do not overlap, the weight is read back exactly. -/
theorem orthogonal_superposition_is_exact {U ι : Type*} [DecidableEq U] [Fintype ι]
    (image : U → ι → ℝ) (hunit : ∀ u, ∑ i, image u i * image u i = 1)
    (horth : ∀ u v, u ≠ v → ∑ i, image u i * image v i = 0)
    (signs : Finset U) (weight : U → ℝ) (v : U) (hv : v ∈ signs) :
    ∑ i, (∑ u in signs, weight u * image u i) * image v i = weight v := by
  have h := superposition_reads_back image 0 hunit (fun u w huw => by rw [horth u w huw]; simp)
    signs weight v hv
  rw [zero_mul] at h
  exact sub_eq_zero.mp (abs_nonpos_iff.mp h)

/-! ### A share that follows success

Several routes predict the same text. `joint t i` is the probability route `i` gave to
the first `t` signs, and `w i` its share at the start. -/

/-- **Following success is one mixture over the whole text.** The joined probability
of the next sign, given the text so far, is the routes' own predictions of it, each
weighted by its share of the joined probability so far: the share of a route rises
and falls with how well it has predicted, with no rule added. -/
theorem following_success_is_one_mixture {ι : Type*} [Fintype ι] (w : ι → ℝ)
    (joint p : ℕ → ι → ℝ) (hstep : ∀ t i, joint (t + 1) i = joint t i * p t i) (t : ℕ)
    (hmix : ∑ i, w i * joint t i ≠ 0) :
    (∑ i, w i * joint (t + 1) i) / (∑ i, w i * joint t i)
      = ∑ i, (w i * joint t i / ∑ j, w j * joint t j) * p t i := by
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [hstep t i]
  field_simp
  ring

/-- **Over any text, within the log of its share of the best route.** The mixture
of the routes over the whole text loses, against any one route, at most the log of
one over that route's starting share, however long the text. -/
theorem whole_text_within_best_route {ι : Type*} [Fintype ι] (w joint : ι → ℝ) (i : ι)
    (hw : ∀ j, 0 ≤ w j) (hj : ∀ j, 0 ≤ joint j) (hwi : 0 < w i) (hji : 0 < joint i) :
    -Real.log (∑ j, w j * joint j) ≤ -Real.log (joint i) + Real.log (1 / w i) := by
  have h1 : w i * joint i ≤ ∑ j, w j * joint j :=
    Finset.single_le_sum (f := fun j => w j * joint j) (fun j _ => mul_nonneg (hw j) (hj j))
      (Finset.mem_univ i)
  have h2 := Real.log_le_log (mul_pos hwi hji) h1
  rw [Real.log_mul hwi.ne' hji.ne'] at h2
  rw [one_div, Real.log_inv]
  linarith

/-! ### What a mixer can gain, and what larger units can save -/

/-- **An even join is within one bit of the better part at every token.** Whatever two
routes say of a token, joining them half and half loses at most `log 2` against the
better of the two. Choosing the right part at every token, which no mixer can do, is
therefore never worth more than one bit per token over the even join. -/
theorem even_join_within_one_bit {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hpos : 0 < max p q) :
    -Real.log ((p + q) / 2) ≤ -Real.log (max p q) + Real.log 2 := by
  have h1 : max p q / 2 ≤ (p + q) / 2 := by
    rcases le_total p q with h | h
    · rw [max_eq_right h]; linarith
    · rw [max_eq_left h]; linarith
  have h2 := Real.log_le_log (by positivity : 0 < max p q / 2) h1
  rw [Real.log_div hpos.ne' (by norm_num : (2 : ℝ) ≠ 0)] at h2
  linarith

/-- **Larger units save only the body.** A reader spends `body` per position and
`spell` per sign on spelling the unit out. With `k` signs per position its cost per
sign is `body / k + spell`. Against one sign per position that is a saving, and the
cost never falls below the spelling: however large the unit, the share `spell / (body
+ spell)` of the cost remains. -/
theorem larger_units_save_only_the_body {body spell : ℝ} {k : ℕ} (hb : 0 ≤ body)
    (hk : 1 ≤ k) : spell ≤ body / k + spell ∧ body / k + spell ≤ body + spell := by
  have hk' : (1 : ℝ) ≤ k := by exact_mod_cast hk
  constructor
  · have : 0 ≤ body / k := div_nonneg hb (by linarith)
    linarith
  · have : body / k ≤ body := div_le_self hb hk'
    linarith

/-- With nothing spent on spelling, `k` signs per position cost exactly a `k`-th. -/
theorem units_divide_the_body {body : ℝ} {k : ℕ} (hk : 0 < k) : body / k * k = body := by
  have : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  field_simp

end IlmTheory.Layers
