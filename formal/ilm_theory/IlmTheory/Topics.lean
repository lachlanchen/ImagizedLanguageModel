import Mathlib
import IlmTheory.Mixer
import IlmTheory.Attention
import IlmTheory.Binding
import IlmTheory.Dynamics

/-!
# Topics: a field read through shares of topics, and how such a reading learns

`Bag.lean` shows that a source that is a mixture of topics is read from the superposed image of the
past by a softmax of linear readings (the shares) and then a mixture of the topics' own predictions,
and that this is neither a linear nor a quadratic reading. This module is about a learner that reads
its field in that way, sign by sign, where a sign is a path of yes/no questions.

* **One model, question by question.** The mixture's estimate at each question, made with the shares
  as they stand after the answers so far, multiplies along the path to the mixture of the topics'
  probabilities of the whole path (`sequential_eq_joint`); the shares that result are the shares the
  whole path gives (`share_cons`). So mixing at every question is not an approximation.
* **What a topic costs.** Over any run of answers the mixture is behind any one topic by at most the
  cost of that topic's share (`log_loss_within_share`).
* **How the topics learn.** The slope of the log likelihood of a run in one topic's exponent at one
  question is that topic's share after the run times (answer − its estimate)
  (`hasDerivAt_log_topic_term`).
* **How the shares learn.** In the score of one topic the slope is its share after the run less its
  share before (`hasDerivAt_log_share_score`), and if the scores are read from a field, what the
  shares want of the field is the sum over topics of that difference times the topic's reading
  (`hasDerivAt_log_mixture_direction`).
* **Why the topics must start apart.** Topics that say the same of every answer cannot be told apart by
  any run: the shares do not move (`share_of_equal_topics`), so each topic takes its share of one
  common step and they stay the same.
-/

namespace IlmTheory.Topics

open Finset

variable {T : Type*} [Fintype T]

section Run

/-- What a set of topics with shares `w` gives a run of answers. An element of the run is what each
topic gave one answer. -/
def joint (w : T → ℝ) (fs : List (T → ℝ)) : ℝ := ∑ t, w t * (fs.map fun f => f t).prod

/-- What the mixture gives one answer. -/
def step (w : T → ℝ) (f : T → ℝ) : ℝ := ∑ t, w t * f t

/-- The shares after an answer: each topic's share times what it gave the answer, over what the
mixture gave it. -/
noncomputable def update (w : T → ℝ) (f : T → ℝ) : T → ℝ := fun t => w t * f t / step w f

/-- The share of a topic after a run of answers. -/
noncomputable def share (w : T → ℝ) (fs : List (T → ℝ)) (t : T) : ℝ :=
  w t * (fs.map fun f => f t).prod / joint w fs

/-- The mixture's estimates question by question, each made with the shares as they stand after the
answers before it. -/
noncomputable def sequential (w : T → ℝ) : List (T → ℝ) → ℝ
  | [] => 1
  | f :: fs => step w f * sequential (update w f) fs

theorem joint_nil (w : T → ℝ) : joint w [] = ∑ t, w t := by simp [joint]

theorem joint_cons (w : T → ℝ) (f : T → ℝ) (fs : List (T → ℝ)) (h : step w f ≠ 0) :
    joint w (f :: fs) = step w f * joint (update w f) fs := by
  unfold joint update
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [List.map_cons, List.prod_cons]
  rw [show w t * f t / step w f * (fs.map fun g => g t).prod
      = w t * (f t * (fs.map fun g => g t).prod) / step w f by ring, mul_div_assoc']
  exact (mul_div_cancel_left₀ _ h).symm

theorem step_pos (w f : T → ℝ) (hw : ∑ t, w t = 1) (hpos : ∀ t, 0 < w t) (hf : ∀ t, 0 < f t) :
    0 < step w f := by
  have hne : (Finset.univ : Finset T).Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    rw [h, Finset.sum_empty] at hw
    exact zero_ne_one hw
  exact Finset.sum_pos (fun t _ => mul_pos (hpos t) (hf t)) hne

/-- The shares after an answer add up to one. -/
theorem update_sum (w f : T → ℝ) (h : step w f ≠ 0) : ∑ t, update w f t = 1 := by
  unfold update
  rw [← Finset.sum_div]
  exact div_self h

theorem update_pos (w f : T → ℝ) (hw : ∑ t, w t = 1) (hpos : ∀ t, 0 < w t) (hf : ∀ t, 0 < f t) (t : T) :
    0 < update w f t :=
  div_pos (mul_pos (hpos t) (hf t)) (step_pos w f hw hpos hf)

/-- **One model, question by question.** The estimates the mixture makes at each question with the
shares as they then stand multiply to the mixture of what the topics give the whole run. -/
theorem sequential_eq_joint (fs : List (T → ℝ)) :
    ∀ w : T → ℝ, ∑ t, w t = 1 → (∀ t, 0 < w t) → (∀ f ∈ fs, ∀ t, 0 < f t) →
      sequential w fs = joint w fs := by
  induction fs with
  | nil =>
    intro w hw _ _
    rw [joint_nil, hw]
    rfl
  | cons f fs ih =>
    intro w hw hpos hf
    have hf0 : ∀ t, 0 < f t := hf f (List.mem_cons_self f fs)
    have hs := step_pos w f hw hpos hf0
    rw [joint_cons w f fs hs.ne']
    show step w f * sequential (update w f) fs = _
    rw [ih (update w f) (update_sum w f hs.ne') (fun t => update_pos w f hw hpos hf0 t)
      (fun g hg t => hf g (List.mem_cons_of_mem f hg) t)]

/-- Updating the shares after each answer gives the shares of the whole run. -/
theorem share_cons (w : T → ℝ) (f : T → ℝ) (fs : List (T → ℝ)) (h : step w f ≠ 0) (t : T) :
    share w (f :: fs) t = share (update w f) fs t := by
  unfold share
  rw [joint_cons w f fs h]
  simp only [List.map_cons, List.prod_cons]
  unfold update
  rw [div_mul_eq_div_div]
  congr 1
  ring

/-- The shares after a run add up to one. -/
theorem share_sum (w : T → ℝ) (fs : List (T → ℝ)) (h : joint w fs ≠ 0) : ∑ t, share w fs t = 1 := by
  unfold share
  rw [← Finset.sum_div]
  exact div_self h

omit [Fintype T] in
theorem prod_nonneg_of (fs : List (T → ℝ)) (hf : ∀ f ∈ fs, ∀ t, 0 ≤ f t) (t : T) :
    0 ≤ (fs.map fun f => f t).prod := by
  apply List.prod_nonneg
  intro a ha
  rw [List.mem_map] at ha
  obtain ⟨g, hg, rfl⟩ := ha
  exact hf g hg t

omit [Fintype T] in
theorem prod_pos_of (fs : List (T → ℝ)) (hf : ∀ f ∈ fs, ∀ t, 0 < f t) (t : T) :
    0 < (fs.map fun f => f t).prod := by
  apply List.prod_pos
  intro a ha
  rw [List.mem_map] at ha
  obtain ⟨g, hg, rfl⟩ := ha
  exact hf g hg t

/-- The mixture gives a run at least what one topic gives it, times that topic's share. -/
theorem joint_ge_topic (w : T → ℝ) (fs : List (T → ℝ)) (hw : ∀ t, 0 ≤ w t) (hf : ∀ f ∈ fs, ∀ t, 0 ≤ f t)
    (t : T) : w t * (fs.map fun f => f t).prod ≤ joint w fs :=
  Finset.single_le_sum (f := fun s => w s * (fs.map fun f => f s).prod)
    (fun s _ => mul_nonneg (hw s) (prod_nonneg_of fs hf s)) (Finset.mem_univ t)

/-- **What a topic costs.** Over any run of answers the mixture's loss is above the loss of any one
topic by at most the cost of that topic's share, however long the run. -/
theorem log_loss_within_share (w : T → ℝ) (fs : List (T → ℝ)) (hw : ∀ t, 0 < w t)
    (hf : ∀ f ∈ fs, ∀ t, 0 < f t) (t : T) :
    -Real.log (joint w fs) ≤ -Real.log ((fs.map fun f => f t).prod) + Real.log (1 / w t) := by
  have hP := prod_pos_of fs hf t
  have h := joint_ge_topic w fs (fun s => (hw s).le) (fun f hf' s => (hf f hf' s).le) t
  have hlog := Real.log_le_log (mul_pos (hw t) hP) h
  rw [Real.log_mul (hw t).ne' hP.ne'] at hlog
  rw [one_div, Real.log_inv]
  linarith

omit [Fintype T] in
theorem prod_eq_of_equal (fs : List (T → ℝ)) (h : ∀ f ∈ fs, ∀ t s : T, f t = f s) (t s : T) :
    (fs.map fun f => f t).prod = (fs.map fun f => f s).prod := by
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    simp only [List.map_cons, List.prod_cons]
    rw [h f (List.mem_cons_self f fs) t s, ih fun g hg => h g (List.mem_cons_of_mem f hg)]

/-- Topics that give every answer the same give the run what any one of them gives it. -/
theorem joint_of_equal_topics (w : T → ℝ) (fs : List (T → ℝ)) (hw : ∑ t, w t = 1)
    (h : ∀ f ∈ fs, ∀ t s : T, f t = f s) (t : T) : joint w fs = (fs.map fun f => f t).prod := by
  unfold joint
  rw [Finset.sum_congr rfl fun s _ => by rw [prod_eq_of_equal fs h s t], ← Finset.sum_mul, hw, one_mul]

/-- **Why the topics must start apart.** Topics that give every answer the same cannot be told apart
by any run of answers: the share of each after the run is its share before. -/
theorem share_of_equal_topics (w : T → ℝ) (fs : List (T → ℝ)) (hw : ∑ t, w t = 1)
    (h : ∀ f ∈ fs, ∀ t s : T, f t = f s) (t : T) (hP : (fs.map fun f => f t).prod ≠ 0) :
    share w fs t = w t := by
  unfold share
  rw [joint_of_equal_topics w fs hw h t, mul_div_assoc, div_self hP, mul_one]

end Run

section Learning

/-- What a unit that says `squash z` for yes gives the answer `y`. -/
noncomputable def gives : Bool → ℝ → ℝ
  | true, z => Mixer.squash z
  | false, z => 1 - Mixer.squash z

/-- The answer as a number. -/
def num : Bool → ℝ
  | true => 1
  | false => 0

theorem hasDerivAt_squash (z : ℝ) :
    HasDerivAt Mixer.squash (Mixer.squash z * (1 - Mixer.squash z)) z := by
  have h1 : HasDerivAt (fun x : ℝ => Real.exp x) (Real.exp z) z := Real.hasDerivAt_exp z
  have h2 : HasDerivAt (fun x : ℝ => 1 + Real.exp x) (Real.exp z) z := h1.const_add 1
  have hpos : (1 + Real.exp z) ≠ 0 := by positivity
  have h := h1.div h2 hpos
  have hv : Mixer.squash z * (1 - Mixer.squash z)
      = (Real.exp z * (1 + Real.exp z) - Real.exp z * Real.exp z) / (1 + Real.exp z) ^ 2 := by
    unfold Mixer.squash
    field_simp
    ring
  rw [hv]
  exact h

theorem hasDerivAt_gives (y : Bool) (z : ℝ) :
    HasDerivAt (gives y) (gives y z * (num y - Mixer.squash z)) z := by
  cases y
  · have h := (hasDerivAt_squash z).const_sub 1
    have hv : gives false z * (num false - Mixer.squash z) = -(Mixer.squash z * (1 - Mixer.squash z)) := by
      show (1 - Mixer.squash z) * (0 - Mixer.squash z) = _
      ring
    rw [hv]
    exact h
  · have hv : gives true z * (num true - Mixer.squash z) = Mixer.squash z * (1 - Mixer.squash z) := rfl
    rw [hv]
    exact hasDerivAt_squash z

/-- **How a topic's term learns.** Write the likelihood of a run as `A + B * gives y z`: `z` is one
topic's exponent at one question whose answer was `y`, `B` is that topic's share times what it gave
the other answers of the run, and `A` is what the other topics gave the run. The slope of the log
likelihood in `z` is the topic's share after the run times (answer − the topic's estimate). -/
theorem hasDerivAt_log_topic_term (A B : ℝ) (y : Bool) (z : ℝ) (h : A + B * gives y z ≠ 0) :
    HasDerivAt (fun x => Real.log (A + B * gives y x))
      (B * gives y z / (A + B * gives y z) * (num y - Mixer.squash z)) z := by
  have h1 : HasDerivAt (fun x => A + B * gives y x) (B * (gives y z * (num y - Mixer.squash z))) z :=
    ((hasDerivAt_gives y z).const_mul B).const_add A
  have h2 := h1.log h
  have e : B * gives y z / (A + B * gives y z) * (num y - Mixer.squash z)
      = B * (gives y z * (num y - Mixer.squash z)) / (A + B * gives y z) := by ring
  rw [e]
  exact h2

/-- With one topic only the slope is the familiar one: answer − estimate. -/
theorem one_topic_slope (B : ℝ) (y : Bool) (z : ℝ) (h : B * gives y z ≠ 0) :
    B * gives y z / (0 + B * gives y z) * (num y - Mixer.squash z) = num y - Mixer.squash z := by
  rw [zero_add, div_self h, one_mul]

/-- **Beside a partner a term is moved less.** The share that multiplies a term's slope is at most
one: `A` is what the others (other topics, or a learner trained apart) give the run. -/
theorem share_after_le_one {A w : ℝ} (hA : 0 ≤ A) (hw : 0 < w) : w / (A + w) ≤ 1 := by
  rw [div_le_one (by linarith)]
  linarith

/-- It is below one as soon as the others give the run any weight at all. -/
theorem share_after_lt_one {A w : ℝ} (hA : 0 < A) (hw : 0 < w) : w / (A + w) < 1 := by
  rw [div_lt_one (by linarith)]
  linarith

/-- The more the others give the run, the less the term is moved. -/
theorem share_after_antitone {A A' w : ℝ} (hA : 0 ≤ A) (h : A ≤ A') (hw : 0 < w) :
    w / (A' + w) ≤ w / (A + w) := by
  rw [div_le_div_iff (by linarith) (by linarith)]
  nlinarith

/-- **A term that starts far behind is hardly moved.** If what the term gives the run is at most `ε`
times what the others give it, its share is at most `ε`: a network that begins knowing nothing, beside
a learner that already knows much, receives a slope `ε` times the slope it would receive alone. -/
theorem share_after_le_of_behind {A w ε : ℝ} (hA : 0 < A) (hw : 0 < w) (h : w ≤ ε * A) :
    w / (A + w) ≤ ε := by
  have hε : 0 < ε := by
    by_contra hneg
    have : ε * A ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (not_lt.1 hneg) hA.le
    linarith
  rw [div_le_iff (by linarith)]
  nlinarith

variable [DecidableEq T]

/-- What a mixture with shares that are a softmax of scores gives a run, written in the score of one
topic: `L t` is what topic `t` gave the run. -/
theorem mixture_in_one_score (a L : T → ℝ) (s : T) :
    ∑ t, Attention.weight a t * L t
      = (L s * Real.exp (a s) + ∑ t in Finset.univ.erase s, Real.exp (a t) * L t)
        / (Real.exp (a s) + ∑ t in Finset.univ.erase s, Real.exp (a t)) := by
  have hZ : ∑ b, Real.exp (a b) = Real.exp (a s) + ∑ t in Finset.univ.erase s, Real.exp (a t) :=
    (Finset.add_sum_erase Finset.univ (fun t => Real.exp (a t)) (Finset.mem_univ s)).symm
  have hN : ∑ t, Real.exp (a t) * L t
      = Real.exp (a s) * L s + ∑ t in Finset.univ.erase s, Real.exp (a t) * L t :=
    (Finset.add_sum_erase Finset.univ (fun t => Real.exp (a t) * L t) (Finset.mem_univ s)).symm
  have h1 : ∑ t, Attention.weight a t * L t = (∑ t, Real.exp (a t) * L t) / ∑ b, Real.exp (a b) := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun t _ => ?_
    unfold Attention.weight
    ring
  rw [h1, hN, hZ, mul_comm (Real.exp (a s)) (L s)]

/-- **How the shares learn.** As the score `x` of one topic moves, the log likelihood of a run moves
by that topic's share after the run less its share before. `q` is what the topic gave the run, `b`
what the other topics gave it weighted by the exponentials of their scores, `c` the sum of those
exponentials (the form of `mixture_in_one_score`). -/
theorem hasDerivAt_log_share_score {q b c : ℝ} (hc : 0 < c) (x : ℝ) (hpos : 0 < q * Real.exp x + b) :
    HasDerivAt (fun u => Real.log ((q * Real.exp u + b) / (Real.exp u + c)))
      (q * Real.exp x / (q * Real.exp x + b) - Real.exp x / (Real.exp x + c)) x := by
  have h := Binding.route_score_derivative hc x hpos
  refine h.congr_of_eventuallyEq ?_
  have hopen : ∀ᶠ u in nhds x, 0 < q * Real.exp u + b := by
    have hcont : Continuous fun u : ℝ => q * Real.exp u + b := by fun_prop
    exact hcont.continuousAt.eventually (lt_mem_nhds hpos)
  filter_upwards [hopen] with u hu
  rw [Real.log_div hu.ne' (add_pos (Real.exp_pos u) hc).ne']

end Learning

section Field

variable [Nonempty T]

/-- **What the shares want of the field.** Let the scores of the topics be read from a field, so that
moving the field along one direction moves the score of topic `t` at the rate `d t`. Then the log
likelihood of a run (`L t` what topic `t` gave it) moves at the rate of the sum over topics of
(share after the run − share before) times `d t`. -/
theorem hasDerivAt_log_mixture_direction (a L d : T → ℝ) (hL : ∀ t, 0 < L t) :
    HasDerivAt
      (fun u => Real.log (∑ t, L t * Real.exp (a t + u * d t))
        - Real.log (∑ t, (1 : ℝ) * Real.exp (a t + u * d t)))
      (∑ t, (tilt L a t - tilt (fun _ => (1 : ℝ)) a t) * d t) 0 := by
  have h := (logZ_line_deriv L a d hL).sub (logZ_line_deriv (fun _ => (1 : ℝ)) a d fun _ => one_pos)
  have e : ∑ t, (tilt L a t - tilt (fun _ => (1 : ℝ)) a t) * d t
      = ∑ t, tilt L a t * d t - ∑ t, tilt (fun _ => (1 : ℝ)) a t * d t := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    ring
  rw [e]
  exact h

omit [Nonempty T] in
/-- The share before the run is the softmax of the scores. -/
theorem tilt_one_eq_weight (a : T → ℝ) (t : T) : tilt (fun _ => (1 : ℝ)) a t = Attention.weight a t := by
  unfold tilt partition Attention.weight
  simp

/-- The share after the run is the share before times what the topic gave the run, over what the
mixture gave it. -/
theorem tilt_eq_share_after (a L : T → ℝ) (t : T) :
    tilt L a t = Attention.weight a t * L t / ∑ s, Attention.weight a s * L s := by
  have hZ : (∑ b, Real.exp (a b)) ≠ 0 :=
    (Finset.sum_pos (fun b _ => Real.exp_pos (a b)) Finset.univ_nonempty).ne'
  have h1 : ∑ s, Attention.weight a s * L s = (∑ s, L s * Real.exp (a s)) / ∑ b, Real.exp (a b) := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun s _ => ?_
    unfold Attention.weight
    ring
  unfold tilt partition
  rw [h1]
  unfold Attention.weight
  field_simp [hZ]
  ring

end Field

end IlmTheory.Topics
