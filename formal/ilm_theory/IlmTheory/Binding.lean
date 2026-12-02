import Mathlib
import IlmTheory.Reply

/-!
# Who did what, and how surely

A writer that turns two facts of a pictured page into two sentences of its own can copy every content word and
still say something the page does not: the participants exchanged, or a "possibly" moved from one fact to the
other. Answers to `claude-codex-link/grounded-dictionary-writer.md` and the six notes before it.

1. **The same words, another statement** (`same_words_one_reading`, `arrangements_count`,
   `content_reader_at_most_one`, `hedge_moved_same_marks`, `placements_count`, `mark_count_reader_at_most_one`).
   Of the `k!` arrangements of `k` copied participants one says what the page says; of the placements of `m`
   qualifiers on `n` facts, one. A writer that takes from the page only which words it holds answers one of them.
2. **A condition that can be checked on free output** (`EditOf`, `Follows`, `right_after_followed_edit`,
   `right_wherever_edits_reach`, `right_on_both_follows`, `unchanged_reply_one_wrong`, `all_pass_chance_le`).
   Change one field of the page. If the reply changes in that field to the new value and in no other, a right reply
   stays right; so one right page and followed edits make every page the edits reach right. The premise is
   `Follows`, and it is the thing to be learned and measured.
3. **The loss that sees it** (`log_pair_le`, `blind_pair_loss`, `pair_loss_certifies_reading`, `likelihood_splits`,
   `blind_binding_term`). Over a pair of pages that differ in who did what, a writer that cannot tell them apart
   loses at least `2 log 2`; the likelihood of a reply splits into the words and the binding, and the binding part
   of a blind writer stays at chance however well the words are learned.
4. **Routes that share a gate** (`route_score_derivative`, `unable_route_gradient`, `sole_route_gradient`,
   `shared_gate_costs_old_positions`, `best_shared_gate`). A new target sends each route's score its share in the
   target less its share beforehand; a route that cannot write it is pushed down, and where the positions that need
   the new route cannot be told from those that need the old, the old ones pay.
5. **Renaming and what training leaves open** (`right_at_one_right_at_all`, `wrong_at_one_wrong_at_all`,
   `equivariant_yet_excluded`, `training_leaves_cell_free`). A reader that commutes with renaming the stages is
   right on all of them or on none: the symmetry carries a modifier's effect across the names and does not say
   what the effect is. Two readers that agree on every training item can differ on any item outside it.
-/

namespace IlmTheory.Binding

open Finset

open Classical

section Roles

variable {R V : Type*} [Fintype R]

omit [Fintype R] in
/-- With distinct participants, an arrangement of the copied words says what the page says only if it is the
page's own. -/
theorem same_words_one_reading (r : R → V) (hr : Function.Injective r) (π : Equiv.Perm R) :
    r ∘ π = r ↔ π = 1 := by
  constructor
  · intro h
    ext x
    simpa using hr (congrFun h x)
  · rintro rfl
    rfl

/-- The arrangements of `k` copied participants number `k!`; all hold the same words (`Reply.values_perm`). -/
theorem arrangements_count : Fintype.card (Equiv.Perm R) = (Fintype.card R).factorial :=
  Fintype.card_perm

/-- A writer that takes from the page only which words it holds answers at most one of the pages that hold the
same participants in other roles. -/
theorem content_reader_at_most_one (w : Multiset V → (R → V)) (r : R → V) (hr : Function.Injective r) :
    (univ.filter fun π : Equiv.Perm R => w (Reply.values (r ∘ π)) = r ∘ π).card ≤ 1 := by
  rw [Finset.card_le_one]
  intro π hπ τ hτ
  simp only [mem_filter, mem_univ, true_and] at hπ hτ
  rw [Reply.values_perm] at hπ hτ
  have h : r ∘ π = r ∘ τ := hπ.symm.trans hτ
  ext x
  exact hr (congrFun h x)

end Roles

section Hedge

variable {F : Type*} [Fintype F]

omit [Fintype F] in
/-- One qualifier on either of two facts: the same number of marks, another statement. -/
theorem hedge_moved_same_marks {a b : F} (hab : a ≠ b) :
    ({a} : Finset F).card = ({b} : Finset F).card ∧ ({a} : Finset F) ≠ {b} := by
  refine ⟨by simp, ?_⟩
  intro h
  exact hab (Finset.singleton_injective h)

/-- The placements of `m` qualifiers on the facts of a reply. -/
theorem placements_count (m : ℕ) :
    ((univ : Finset F).powersetCard m).card = (Fintype.card F).choose m := by
  rw [Finset.card_powersetCard, Finset.card_univ]

/-- A writer that takes from the page only how many qualifiers it holds answers at most one placement of them. -/
theorem mark_count_reader_at_most_one (w : ℕ → Finset F) (m : ℕ) :
    (((univ : Finset F).powersetCard m).filter fun h => w h.card = h).card ≤ 1 := by
  rw [Finset.card_le_one]
  intro h hh g hg
  simp only [mem_filter, mem_powersetCard] at hh hg
  calc h = w h.card := hh.2.symm
    _ = w m := by rw [hh.1.2]
    _ = w g.card := by rw [hg.1.2]
    _ = g := hg.2

end Hedge

section Edits

variable {S : Type*} {ι : Type*} {V : ι → Type*}

/-- An edit of field `i`: the two pages support the same thing in every other field. -/
def EditOf (m : S → ∀ i, V i) (i : ι) (s s' : S) : Prop := ∀ j, j ≠ i → m s' j = m s j

/-- The reply follows an edit of field `i`: its field `i` takes the new page's value and its other fields stay. -/
def Follows (m W : S → ∀ i, V i) (i : ι) (s s' : S) : Prop :=
  W s' i = m s' i ∧ ∀ j, j ≠ i → W s' j = W s j

/-- A right reply stays right across an edit it follows. -/
theorem right_after_followed_edit (m W : S → ∀ i, V i) {i : ι} {s s' : S}
    (he : EditOf m i s s') (hf : Follows m W i s s') (hs : W s = m s) : W s' = m s' := by
  funext j
  by_cases hj : j = i
  · subst hj
    exact hf.1
  · rw [hf.2 j hj, he j hj, hs]

/-- One right page, and every edit followed: every page the edits reach is right. -/
theorem right_wherever_edits_reach (m W : S → ∀ i, V i) (E : S → S → Prop)
    (hE : ∀ s s', E s s' → ∃ i, EditOf m i s s' ∧ Follows m W i s s') {s₀ s : S}
    (h0 : W s₀ = m s₀) (hreach : Relation.ReflTransGen E s₀ s) : W s = m s := by
  induction hreach with
  | refl => exact h0
  | tail _ hstep ih =>
    obtain ⟨i, he, hf⟩ := hE _ _ hstep
    exact right_after_followed_edit m W he hf ih

/-- The condition is also necessary: replies right on both pages of an edit follow it. -/
theorem right_on_both_follows (m W : S → ∀ i, V i) {i : ι} {s s' : S}
    (he : EditOf m i s s') (hs : W s = m s) (hs' : W s' = m s') : Follows m W i s s' := by
  refine ⟨by rw [hs'], fun j hj => ?_⟩
  rw [hs', hs, he j hj]

/-- A reply that does not change when the edited field does is wrong on one of the two pages. -/
theorem unchanged_reply_one_wrong (m W : S → ∀ i, V i) {i : ι} {s s' : S}
    (hchg : m s' i ≠ m s i) (hsame : W s' = W s) : ¬ (W s = m s ∧ W s' = m s') := by
  rintro ⟨h1, h2⟩
  apply hchg
  rw [← h2, hsame, h1]

/-- If a share `ε` of the edits is not followed, `n` edits drawn at random all pass with chance at most
`exp (−ε n)`. -/
theorem all_pass_chance_le {ε : ℝ} (h1 : ε ≤ 1) (n : ℕ) :
    (1 - ε) ^ n ≤ Real.exp (-(ε * n)) := by
  have h : 1 - ε ≤ Real.exp (-ε) := by
    have := Real.add_one_le_exp (-ε)
    linarith
  calc (1 - ε) ^ n ≤ (Real.exp (-ε)) ^ n := pow_le_pow_left (by linarith) h n
    _ = Real.exp (-(ε * n)) := by
      rw [← Real.exp_nat_mul]
      congr 1
      ring

end Edits

section PairLoss

/-- Two shares of one unit of mass: their logs sum to at most the logs of two halves. -/
theorem log_pair_le {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b ≤ 1) :
    Real.log a + Real.log b ≤ -(2 * Real.log 2) := by
  have hsq : (a + b) * (a + b) ≤ 1 * 1 := mul_self_le_mul_self (by linarith) hab
  have hprod : a * b ≤ 1 / 4 := by nlinarith [sq_nonneg (a - b)]
  have h := Real.log_le_log (mul_pos ha hb) hprod
  rw [Real.log_mul ha.ne' hb.ne'] at h
  have h4 : Real.log (1 / 4 : ℝ) = -(2 * Real.log 2) := by
    have e : (1 / 4 : ℝ) = (2 ^ 2)⁻¹ := by norm_num
    rw [e, Real.log_inv, Real.log_pow]
    push_cast
    ring
  linarith

variable {Y : Type*} [Fintype Y]

/-- A writer that gives two pages the same distribution over replies, where the right replies of the two are
disjoint, loses at least `2 log 2` on the pair. -/
theorem blind_pair_loss (p : Y → ℝ) (hp : ∀ y, 0 ≤ p y) (hsum : ∑ y, p y = 1) (A B : Finset Y)
    (hAB : Disjoint A B) (hA : 0 < ∑ y ∈ A, p y) (hB : 0 < ∑ y ∈ B, p y) :
    Real.log (∑ y ∈ A, p y) + Real.log (∑ y ∈ B, p y) ≤ -(2 * Real.log 2) := by
  apply log_pair_le hA hB
  rw [← Finset.sum_union hAB, ← hsum]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun y _ _ => hp y)

/-- So a pair loss below `2 log 2` shows that the writer gives the two pages different distributions. -/
theorem pair_loss_certifies_reading (p q : Y → ℝ) (hp : ∀ y, 0 ≤ p y) (hsum : ∑ y, p y = 1) (A B : Finset Y)
    (hAB : Disjoint A B) (hA : 0 < ∑ y ∈ A, p y) (hB : 0 < ∑ y ∈ B, q y)
    (h : -(2 * Real.log 2) < Real.log (∑ y ∈ A, p y) + Real.log (∑ y ∈ B, q y)) : p ≠ q := by
  rintro rfl
  exact absurd (blind_pair_loss p hp hsum A B hAB hA hB) (not_le.mpr h)

/-- The log-likelihood of the right reading is that of either reading of the same words, plus the log of the right
reading's share between the two. -/
theorem likelihood_splits {a b : ℝ} (ha : 0 < a) (hb : 0 ≤ b) :
    Real.log a = Real.log (a + b) + Real.log (a / (a + b)) := by
  have hpos : 0 < a + b := by linarith
  rw [Real.log_div ha.ne' hpos.ne']
  ring

/-- The binding parts of a writer that cannot tell the two pages apart sum to at most `−2 log 2`, whatever mass it
gives the two readings together. -/
theorem blind_binding_term {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    Real.log (a / (a + b)) + Real.log (b / (a + b)) ≤ -(2 * Real.log 2) := by
  have hpos : 0 < a + b := by linarith
  apply log_pair_le (div_pos ha hpos) (div_pos hb hpos)
  rw [← add_div, div_self hpos.ne']

end PairLoss

section Routes

/-- Routes weighted by a softmax of their scores. As the score `t` of one route moves, the log-likelihood of the
target moves by that route's share in the target less its share beforehand. `q` is the route's probability of the
target, `b` what the other routes give it, `c` the other routes' weight. -/
theorem route_score_derivative {q b c : ℝ} (hc : 0 < c) (t : ℝ) (hpos : 0 < q * Real.exp t + b) :
    HasDerivAt (fun x => Real.log (q * Real.exp x + b) - Real.log (Real.exp x + c))
      (q * Real.exp t / (q * Real.exp t + b) - Real.exp t / (Real.exp t + c)) t := by
  have h1 : HasDerivAt (fun x => q * Real.exp x + b) (q * Real.exp t) t := by
    simpa using ((Real.hasDerivAt_exp t).const_mul q).add_const b
  have h2 : HasDerivAt (fun x => Real.exp x + c) (Real.exp t) t := by
    simpa using (Real.hasDerivAt_exp t).add_const c
  have hden : 0 < Real.exp t + c := add_pos (Real.exp_pos t) hc
  exact (h1.log hpos.ne').sub (h2.log hden.ne')

/-- A route that cannot write the target is pushed down by its share. -/
theorem unable_route_gradient (b c t : ℝ) :
    (0 : ℝ) * Real.exp t / (0 * Real.exp t + b) - Real.exp t / (Real.exp t + c)
      = -(Real.exp t / (Real.exp t + c)) := by
  simp

/-- The only route that can write the target is pulled up by the share of all the others. -/
theorem sole_route_gradient {q c : ℝ} (hq : 0 < q) (hc : 0 < c) (t : ℝ) :
    q * Real.exp t / (q * Real.exp t + 0) - Real.exp t / (Real.exp t + c) = c / (Real.exp t + c) := by
  have he := Real.exp_pos t
  have h1 : q * Real.exp t ≠ 0 := (mul_pos hq he).ne'
  have h2 : Real.exp t + c ≠ 0 := (add_pos he hc).ne'
  rw [add_zero, div_self h1, one_sub_div h2]
  congr 1
  ring

/-- A gate `g` towards a new route, shared by positions that need the old one: each of those pays `−log (1 − g)`. -/
theorem shared_gate_costs_old_positions {g : ℝ} (h0 : 0 < g) (h1 : g < 1) : 0 < -Real.log (1 - g) := by
  have : Real.log (1 - g) < 0 := Real.log_neg (by linarith) (by linarith)
  linarith

/-- Where a share `f` of the positions that look alike needs the new route, no shared gate does better than
`g = f`. -/
theorem best_shared_gate {f g : ℝ} (hf0 : 0 < f) (hf1 : f < 1) (hg0 : 0 < g) (hg1 : g < 1) :
    f * Real.log g + (1 - f) * Real.log (1 - g) ≤ f * Real.log f + (1 - f) * Real.log (1 - f) := by
  have hf' : 0 < 1 - f := by linarith
  have hg' : 0 < 1 - g := by linarith
  have h1 : Real.log (g / f) ≤ g / f - 1 := Real.log_le_sub_one_of_pos (div_pos hg0 hf0)
  have h2 : Real.log ((1 - g) / (1 - f)) ≤ (1 - g) / (1 - f) - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hg' hf')
  rw [Real.log_div hg0.ne' hf0.ne'] at h1
  rw [Real.log_div hg'.ne' hf'.ne'] at h2
  have e1 : f * (g / f - 1) = g - f := by
    field_simp
  have e2 : (1 - f) * ((1 - g) / (1 - f) - 1) = (1 - g) - (1 - f) := by
    field_simp
  have h1' := mul_le_mul_of_nonneg_left h1 hf0.le
  have h2' := mul_le_mul_of_nonneg_left h2 hf'.le
  rw [e1] at h1'
  rw [e2] at h2'
  nlinarith [h1', h2']

end Routes

section Renaming

variable {N Q : Type*}

/-- A reader that commutes with renaming the stages, on a task whose answer does too: right at one request, right
at every renaming of it. -/
theorem right_at_one_right_at_all (act : Equiv.Perm N → Q → Q) (choose target : Q → N)
    (hc : ∀ p q, choose (act p q) = p (choose q)) (ht : ∀ p q, target (act p q) = p (target q))
    {q : Q} (h : choose q = target q) (p : Equiv.Perm N) : choose (act p q) = target (act p q) := by
  rw [hc, ht, h]

/-- And wrong at one, wrong at every renaming of it. -/
theorem wrong_at_one_wrong_at_all (act : Equiv.Perm N → Q → Q) (choose target : Q → N)
    (hc : ∀ p q, choose (act p q) = p (choose q)) (ht : ∀ p q, target (act p q) = p (target q))
    {q : Q} (h : choose q ≠ target q) (p : Equiv.Perm N) : choose (act p q) ≠ target (act p q) := by
  rw [hc, ht]
  exact fun h' => h (p.injective h')

/-- The reader that returns the stage a request names commutes with every renaming, and returns the excluded stage
whenever the request excludes the one it names. -/
theorem equivariant_yet_excluded (target : N × Bool → N) (hex : ∀ n, target (n, true) ≠ n) :
    (∀ (p : Equiv.Perm N) (q : N × Bool), Prod.fst ((p q.1, q.2) : N × Bool) = p (Prod.fst q)) ∧
      ∀ n, Prod.fst ((n, true) : N × Bool) ≠ target (n, true) :=
  ⟨fun _ _ => rfl, fun n h => hex n h.symm⟩

/-- Two readers that agree on every training item can differ on any item outside it, in any way. -/
theorem training_leaves_cell_free {X Y : Type*} (f : X → Y) (T : Set X) {x : X} (hx : x ∉ T) (y : Y) :
    ∃ g : X → Y, (∀ z ∈ T, g z = f z) ∧ g x = y := by
  refine ⟨Function.update f x y, fun z hz => ?_, by simp⟩
  have hne : z ≠ x := fun h => hx (h ▸ hz)
  simp [Function.update_noteq hne]

end Renaming

end IlmTheory.Binding
