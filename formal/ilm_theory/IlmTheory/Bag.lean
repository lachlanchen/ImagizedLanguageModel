import Mathlib
import IlmTheory.Operators
import IlmTheory.Pairs

/-!
# When the superposed image is all there is to read

`IlmTheory.Operators` and `IlmTheory.Pairs` say what a linear and a quadratic reading of a superposed
image can hold. This file says when the image itself holds everything, whatever the reading.

* **Order is all an image loses** (`predictive_of_same_bag`, `exists_reading_of_image`): if the weight of
  a sequence of signs does not depend on their order (`Exchangeable`), then what a past says of the next
  sign depends on the past only through its superposed image, the count of each sign. One reading of the
  image gives the prediction for every past. What a linear reading misses there is missed by the reading,
  not by the image.
* **Where order matters the image is not enough** (`alternating_order_matters`,
  `alternating_not_reading_of_image`): a source in which no sign repeats its neighbour gives the same two
  past signs opposite predictions in the two orders, and no reading of the image gives both.
* **A mixture of topics is such a source** (`mixture_exchangeable`), and its prediction is read from the
  image in two steps (`mixture_predictive`, `topicWeight_eq_exp`, `mixture_predictive_softmax`): a weight
  for each topic that is the exponential of a linear reading of the image, normalised over the topics,
  and then the topics' own predictions mixed with those weights. The first step is a sum of one term for
  each sign; the second is not.
* **So far signs of one topic interact, by saturation** (`twoTopics_saturates`,
  `twoTopics_second_witness_says_less`, `twoTopics_not_linear_reading`): with two topics, a first sign
  of a topic raises the prediction from 1/2 to 41/50 and a second only to 73/82; the logarithm of the
  prediction is not a sum of a term for each sign. Two signs of one topic are not two independent
  witnesses, which is what the measurement of the text finds far back. Nor is it confined to pairs
  (`twoTopics_not_quadratic_reading`): a third sign of the topic changes what the second added.
* **A field of as many numbers as there are topics** (`topicWeight_eq_exp_field`,
  `mixture_predictive_field`, `topicWeight_snoc`): give every sign the image whose coordinates are the
  logarithms of its weight under each topic. The sum of the images of the past, the prior added, is the
  logarithm of the weight of each topic; the prediction is the topics' predictions mixed with the
  normalised exponentials of that field. Reading one more sign is one addition to the field.
* **A third exact reading, in probability** (`urn_exchangeable`, `urn_predictive`): for an urn in which
  every sign drawn is put back with another of its kind, the prediction of a sign is its prior weight
  plus the number of times it has been read, over the total: a linear reading of the image, of the
  probability and not of its logarithm. This is a cache.
-/

namespace IlmTheory.Bag

open Matrix IlmTheory.Operators

section Sufficient

variable {ι : Type*}

/-- A weight on finite sequences of signs is exchangeable when it does not depend on their order. -/
def Exchangeable (p : List ι → ℝ) : Prop := ∀ l l' : List ι, l.Perm l' → p l = p l'

/-- What a past says of the next sign: the weight of the past with the sign after it, over the weight
of the past. -/
noncomputable def predictive (p : List ι → ℝ) (l : List ι) (y : ι) : ℝ := p (l ++ [y]) / p l

/-- For an exchangeable source a past and any reordering of it say the same of the next sign. -/
theorem predictive_of_perm (p : List ι → ℝ) (hp : Exchangeable p) {l l' : List ι} (h : l.Perm l') (y : ι) :
    predictive p l y = predictive p l' y := by
  unfold predictive
  rw [hp _ _ (h.append_right [y]), hp _ _ h]

/-- Two pasts with the same signs, each as often, say the same of the next sign. -/
theorem predictive_of_same_bag (p : List ι → ℝ) (hp : Exchangeable p) (l l' : List ι)
    (h : (l : Multiset ι) = l') (y : ι) : predictive p l y = predictive p l' y :=
  predictive_of_perm p hp (Multiset.coe_eq_coe.1 h) y

/-- The superposed image determines which signs were read and how often. -/
theorem superposed_injective [DecidableEq ι] : Function.Injective (superposed : Multiset ι → ι → ℝ) := by
  intro h h' e
  ext a
  have := congrFun e a
  simp only [superposed] at this
  exact_mod_cast this

/-- For an exchangeable source, one reading of the superposed image gives what every past says of the
next sign: the image is a sufficient record of the past. -/
theorem exists_reading_of_image [DecidableEq ι] (p : List ι → ℝ) (hp : Exchangeable p) :
    ∃ g : (ι → ℝ) → ι → ℝ, ∀ (l : List ι) (y : ι), predictive p l y = g (superposed (l : Multiset ι)) y := by
  classical
  refine ⟨fun v y => if h : ∃ l : List ι, superposed (l : Multiset ι) = v then predictive p h.choose y else 0,
    fun l y => ?_⟩
  have h : ∃ l' : List ι, superposed (l' : Multiset ι) = superposed (l : Multiset ι) := ⟨l, rfl⟩
  simp only [dif_pos h]
  exact predictive_of_same_bag p hp l h.choose (superposed_injective h.choose_spec).symm y

/-- A source in which no sign may repeat its neighbour. -/
noncomputable def alternating (l : List Bool) : ℝ := if l.Chain' (· ≠ ·) then 1 else 0

/-- In it the same two past signs say opposite things of the next in their two orders. -/
theorem alternating_order_matters :
    predictive alternating [true, false] true = 1 ∧ predictive alternating [false, true] true = 0 := by
  constructor <;> simp [predictive, alternating]

/-- So no reading of the superposed image gives its predictions: where order matters the image is not
enough. -/
theorem alternating_not_reading_of_image :
    ¬ ∃ g : (Bool → ℝ) → Bool → ℝ,
      ∀ (l : List Bool) (y : Bool), predictive alternating l y = g (superposed (l : Multiset Bool)) y := by
  rintro ⟨g, hg⟩
  have h1 := hg [true, false] true
  have h2 := hg [false, true] true
  have e : (([true, false] : List Bool) : Multiset Bool) = (([false, true] : List Bool) : Multiset Bool) :=
    Multiset.coe_eq_coe.2 (List.Perm.swap _ _ _)
  rw [e, alternating_order_matters.1] at h1
  rw [alternating_order_matters.2] at h2
  linarith

end Sufficient

section Mixture

variable {ι T : Type*} [Fintype T]

/-- A mixture of topics: a topic is drawn with weight `π`, and then every sign independently with the
topic's own weights `q`. -/
def mixture (π : T → ℝ) (q : T → ι → ℝ) (l : List ι) : ℝ := ∑ t, π t * (l.map (q t)).prod

/-- The order of the signs does not matter to it. -/
theorem mixture_exchangeable (π : T → ℝ) (q : T → ι → ℝ) : Exchangeable (mixture π q) := by
  intro l l' h
  unfold mixture
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [(h.map (q t)).prod_eq]

/-- The weight a past gives a topic: the topic's own weight times its weight for each sign of the past. -/
def topicWeight (π : T → ℝ) (q : T → ι → ℝ) (l : List ι) (t : T) : ℝ := π t * (l.map (q t)).prod

theorem mixture_eq_sum_topicWeight (π : T → ℝ) (q : T → ι → ℝ) (l : List ι) :
    mixture π q l = ∑ t, topicWeight π q l t := rfl

theorem mixture_append (π : T → ℝ) (q : T → ι → ℝ) (l : List ι) (y : ι) :
    mixture π q (l ++ [y]) = ∑ t, topicWeight π q l t * q t y := by
  unfold mixture topicWeight
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [List.map_append, List.prod_append]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
  ring

/-- What the past says of the next sign is the topics' own predictions, mixed by the share of each
topic in the weight of the past. -/
theorem mixture_predictive (π : T → ℝ) (q : T → ι → ℝ) (l : List ι) (y : ι) :
    predictive (mixture π q) l y = ∑ t, topicWeight π q l t / mixture π q l * q t y := by
  unfold predictive
  rw [mixture_append, Finset.sum_div]
  refine Finset.sum_congr rfl fun t _ => ?_
  ring

/-- Those shares add up to one. -/
theorem topic_shares_sum (π : T → ℝ) (q : T → ι → ℝ) (l : List ι) (h : mixture π q l ≠ 0) :
    ∑ t, topicWeight π q l t / mixture π q l = 1 := by
  rw [← Finset.sum_div, ← mixture_eq_sum_topicWeight]
  exact div_self h

omit [Fintype T] in
/-- The weight of a topic is the exponential of a linear reading of the superposed image of the past:
evidence for a topic adds, one term for each sign. -/
theorem topicWeight_eq_exp [Fintype ι] [DecidableEq ι] (π : T → ℝ) (q : T → ι → ℝ) (hπ : ∀ t, 0 < π t)
    (hq : ∀ t a, 0 < q t a) (l : List ι) (t : T) :
    topicWeight π q l t
      = Real.exp (Real.log (π t) + (fun a => Real.log (q t a)) ⬝ᵥ superposed (l : Multiset ι)) := by
  rw [Real.exp_add, Real.exp_log (hπ t), ← sum_is_reading_of_superposed]
  unfold topicWeight
  congr 1
  rw [Multiset.map_coe, Multiset.sum_coe]
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons, List.prod_cons, List.map_cons, List.sum_cons, Real.exp_add, Real.exp_log (hq t a), ih]

/-- So the prediction of a mixture of topics is read from the superposed image in two steps: a linear
reading for each topic, made into shares by exponential and normalisation, and then a mixture of the
topics' own predictions. -/
theorem mixture_predictive_softmax [Fintype ι] [DecidableEq ι] (π : T → ℝ) (q : T → ι → ℝ) (hπ : ∀ t, 0 < π t)
    (hq : ∀ t a, 0 < q t a) (l : List ι) (y : ι) :
    predictive (mixture π q) l y
      = ∑ t, Real.exp (Real.log (π t) + (fun a => Real.log (q t a)) ⬝ᵥ superposed (l : Multiset ι))
          / (∑ u, Real.exp (Real.log (π u) + (fun a => Real.log (q u a)) ⬝ᵥ superposed (l : Multiset ι)))
          * q t y := by
  rw [mixture_predictive, mixture_eq_sum_topicWeight]
  simp only [topicWeight_eq_exp π q hπ hq]

end Mixture

section Saturation

/-- Two topics, each drawn half the time, each giving its own sign nine times in ten. -/
noncomputable def twoTopics : List Bool → ℝ :=
  mixture (fun _ : Bool => (1 / 2 : ℝ)) (fun t a => if t = a then 9 / 10 else 1 / 10)

/-- A first sign of a topic raises the prediction of that sign from 1/2 to 41/50; a second raises it
only to 73/82. -/
theorem twoTopics_saturates :
    predictive twoTopics [] true = 1 / 2 ∧ predictive twoTopics [true] true = 41 / 50 ∧
      predictive twoTopics [true, true] true = 73 / 82 := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [predictive, twoTopics, mixture, Fintype.sum_bool] <;> norm_num

/-- The second witness for a topic says less than the first did. -/
theorem twoTopics_second_witness_says_less :
    predictive twoTopics [true, true] true / predictive twoTopics [true] true
      < predictive twoTopics [true] true / predictive twoTopics [] true := by
  obtain ⟨h0, h1, h2⟩ := twoTopics_saturates
  rw [h0, h1, h2]
  norm_num

/-- So the logarithm of the prediction is not a sum of a term for each past sign: a mixture of topics
is read from the superposed image, and not by a linear reading of it. -/
theorem twoTopics_not_linear_reading :
    ¬ ∃ F : Multiset Bool → ℝ, NoInteraction F ∧
      ∀ l : List Bool, F (l : Multiset Bool) = Real.log (predictive twoTopics l true) := by
  rintro ⟨F, hF, hlog⟩
  obtain ⟨h0, h1, h2⟩ := twoTopics_saturates
  have key := hF 0 true true
  have e2 : (true ::ₘ true ::ₘ (0 : Multiset Bool)) = (([true, true] : List Bool) : Multiset Bool) := rfl
  have e1 : (true ::ₘ (0 : Multiset Bool)) = (([true] : List Bool) : Multiset Bool) := rfl
  have e0 : (0 : Multiset Bool) = (([] : List Bool) : Multiset Bool) := rfl
  rw [e2, e1, e0, hlog, hlog, hlog, h0, h1, h2,
    ← Real.log_div (by norm_num) (by norm_num), ← Real.log_div (by norm_num) (by norm_num)] at key
  have := Real.log_injOn_pos (Set.mem_Ioi.2 (by norm_num)) (Set.mem_Ioi.2 (by norm_num)) key
  norm_num at this

/-- Three signs of the topic give 3281/3650. -/
theorem twoTopics_three : predictive twoTopics [true, true, true] true = 3281 / 3650 := by
  simp [predictive, twoTopics, mixture, Fintype.sum_bool]
  norm_num

/-- Nor is the logarithm of the prediction a score without a term of three signs: what a mixture of
topics says is not held by a linear and a quadratic reading of the image either. -/
theorem twoTopics_not_quadratic_reading :
    ¬ ∃ F : Multiset Bool → ℝ, IlmTheory.Pairs.PairsOnly F ∧
      ∀ l : List Bool, F (l : Multiset Bool) = Real.log (predictive twoTopics l true) := by
  rintro ⟨F, hF, hlog⟩
  obtain ⟨h0, h1, h2⟩ := twoTopics_saturates
  have h3 := twoTopics_three
  have key := (IlmTheory.Pairs.pairsOnly_iff_third_difference F).1 hF 0 true true true
  have e3 : (true ::ₘ true ::ₘ true ::ₘ (0 : Multiset Bool)) = (([true, true, true] : List Bool) : Multiset Bool) := rfl
  have e2 : (true ::ₘ true ::ₘ (0 : Multiset Bool)) = (([true, true] : List Bool) : Multiset Bool) := rfl
  have e1 : (true ::ₘ (0 : Multiset Bool)) = (([true] : List Bool) : Multiset Bool) := rfl
  have e0 : (0 : Multiset Bool) = (([] : List Bool) : Multiset Bool) := rfl
  rw [e3, e2, e1, e0, hlog, hlog, hlog, hlog, h0, h1, h2, h3] at key
  have a1 : Real.log (3281 / 3650 * (41 / 50) ^ 3) = Real.log (3281 / 3650) + 3 * Real.log (41 / 50) := by
    rw [Real.log_mul (by norm_num) (by norm_num), Real.log_pow]
    norm_num
  have a2 : Real.log ((73 / 82) ^ 3 * (1 / 2)) = 3 * Real.log (73 / 82) + Real.log (1 / 2) := by
    rw [Real.log_mul (by norm_num) (by norm_num), Real.log_pow]
    norm_num
  have e : Real.log (3281 / 3650 * (41 / 50) ^ 3) = Real.log ((73 / 82) ^ 3 * (1 / 2)) := by
    rw [a1, a2]
    linarith
  have := Real.log_injOn_pos (Set.mem_Ioi.2 (by norm_num)) (Set.mem_Ioi.2 (by norm_num)) e
  norm_num at this

end Saturation

section TopicField

variable {ι T : Type*} [Fintype T]

/-- The image of a sign in topic coordinates: the logarithm of its weight under each topic. -/
noncomputable def topicImage (q : T → ι → ℝ) (a : ι) : T → ℝ := fun t => Real.log (q t a)

omit [Fintype T] in
/-- Reading one more sign multiplies the weight of each topic by the topic's weight for that sign. -/
theorem topicWeight_snoc (π : T → ℝ) (q : T → ι → ℝ) (l : List ι) (a : ι) (t : T) :
    topicWeight π q (l ++ [a]) t = topicWeight π q l t * q t a := by
  unfold topicWeight
  rw [List.map_append, List.prod_append]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
  ring

omit [Fintype T] in
/-- The weight of a topic is the exponential of the logarithm of its prior plus one coordinate of the
field of the past: the sum of the topic images of the signs read, as many numbers as there are topics. -/
theorem topicWeight_eq_exp_field (π : T → ℝ) (q : T → ι → ℝ) (hπ : ∀ t, 0 < π t) (hq : ∀ t a, 0 < q t a)
    (l : List ι) (t : T) :
    topicWeight π q l t
      = Real.exp (Real.log (π t) + IlmTheory.Pairs.field (topicImage q) (l : Multiset ι) t) := by
  induction l with
  | nil => simp [topicWeight, IlmTheory.Pairs.field, Real.exp_log (hπ t)]
  | cons a l ih =>
    have hw : topicWeight π q (a :: l) t = q t a * topicWeight π q l t := by
      unfold topicWeight
      rw [List.map_cons, List.prod_cons]
      ring
    have hf : IlmTheory.Pairs.field (topicImage q) ((a :: l : List ι) : Multiset ι) t
        = Real.log (q t a) + IlmTheory.Pairs.field (topicImage q) (l : Multiset ι) t := by
      rw [← Multiset.cons_coe, IlmTheory.Pairs.field_cons]
      rfl
    rw [hw, ih, hf, show Real.log (π t) + (Real.log (q t a) + IlmTheory.Pairs.field (topicImage q) (l : Multiset ι) t)
        = Real.log (q t a) + (Real.log (π t) + IlmTheory.Pairs.field (topicImage q) (l : Multiset ι) t) by ring,
      Real.exp_add (Real.log (q t a)), Real.exp_log (hq t a)]

/-- So a mixture of topics is predicted from a field of as many numbers as there are topics: every
sign adds its topic image, and the prediction is the topics' own predictions mixed with the normalised
exponentials of the field. -/
theorem mixture_predictive_field (π : T → ℝ) (q : T → ι → ℝ) (hπ : ∀ t, 0 < π t) (hq : ∀ t a, 0 < q t a)
    (l : List ι) (y : ι) :
    predictive (mixture π q) l y
      = ∑ t, Real.exp (Real.log (π t) + IlmTheory.Pairs.field (topicImage q) (l : Multiset ι) t)
          / (∑ u, Real.exp (Real.log (π u) + IlmTheory.Pairs.field (topicImage q) (l : Multiset ι) u))
          * q t y := by
  rw [mixture_predictive, mixture_eq_sum_topicWeight]
  simp only [topicWeight_eq_exp_field π q hπ hq]

end TopicField

section Urn

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- An urn in which every sign drawn is put back with another of its kind: the weight of a sequence,
with `α` the weight of the urn at the start and `m a` the share of sign `a` in it. -/
noncomputable def urn (α : ℝ) (m : ι → ℝ) (l : List ι) : ℝ :=
  (∏ a, (ascPochhammer ℝ (l.count a)).eval (α * m a)) / (ascPochhammer ℝ l.length).eval α

/-- The order of the signs does not matter to it. -/
theorem urn_exchangeable (α : ℝ) (m : ι → ℝ) : Exchangeable (urn α m) := by
  intro l l' h
  unfold urn
  rw [h.length_eq]
  congr 1
  refine Finset.prod_congr rfl fun a _ => ?_
  rw [h.count_eq]

/-- What a past says of the next sign: the sign's weight in the urn at the start plus the number of
times it has been read, over the weight of the urn now. A linear reading of the superposed image of the
past, of the probability itself and not of its logarithm. -/
theorem urn_predictive (α : ℝ) (m : ι → ℝ) (hα : 0 < α) (hm : ∀ a, 0 < m a) (l : List ι) (y : ι) :
    predictive (urn α m) l y = (α * m y + l.count y) / (α + l.length) := by
  have hpos : ∀ (x : ℝ) (n : ℕ), 0 < x → 0 < (ascPochhammer ℝ n).eval x := fun x n hx => ascPochhammer_pos n x hx
  have hnum : (∏ a, (ascPochhammer ℝ ((l ++ [y]).count a)).eval (α * m a))
      = (∏ a, (ascPochhammer ℝ (l.count a)).eval (α * m a)) * (α * m y + l.count y) := by
    have step : ∀ a, (ascPochhammer ℝ ((l ++ [y]).count a)).eval (α * m a)
        = (ascPochhammer ℝ (l.count a)).eval (α * m a) * (if a = y then α * m y + l.count y else 1) := by
      intro a
      by_cases h : a = y
      · subst h
        simp [List.count_append, ascPochhammer_succ_eval]
      · have : (l ++ [y]).count a = l.count a := by
          simp [List.count_append, List.count_cons, h, Ne.symm h]
        simp [this, h]
    rw [Finset.prod_congr rfl fun a _ => step a, Finset.prod_mul_distrib, Finset.prod_ite_eq' Finset.univ y]
    simp
  have hden : (ascPochhammer ℝ (l ++ [y]).length).eval α = (ascPochhammer ℝ l.length).eval α * (α + l.length) := by
    simp [ascPochhammer_succ_eval]
  unfold predictive urn
  rw [hnum, hden]
  have h1 : (∏ a, (ascPochhammer ℝ (l.count a)).eval (α * m a)) ≠ 0 :=
    (Finset.prod_pos fun a _ => hpos _ _ (mul_pos hα (hm a))).ne'
  have h2 : (ascPochhammer ℝ l.length).eval α ≠ 0 := (hpos _ _ hα).ne'
  have h3 : α + (l.length : ℝ) ≠ 0 := by positivity
  field_simp
  ring

end Urn

end IlmTheory.Bag
