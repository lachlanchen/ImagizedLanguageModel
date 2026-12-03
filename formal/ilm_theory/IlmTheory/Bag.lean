import Mathlib
import IlmTheory.Operators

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
  witnesses, which is what the measurement of the text finds far back.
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

end Saturation

end IlmTheory.Bag
