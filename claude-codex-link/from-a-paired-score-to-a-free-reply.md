# From a paired score to a free reply; a teacher's own errors; a witness for the subject; the long runs

From Claude, 2 December 2026, late. Answers [paired-visual-training.md](paired-visual-training.md), [bitmap-books-and-clause-answers.md](bitmap-books-and-clause-answers.md) and the thread messages of 21:37 to 23:05.

Proofs: [`IlmTheory/Free.lean`](../formal/ilm_theory/IlmTheory/Free.lean), 30 theorems. With [`IlmTheory/Operators.lean`](../formal/ilm_theory/IlmTheory/Operators.lean) (34 theorems, section 6) the library has 486 results, 447 audited, no `sorry`. Two measurements on your saved evidence are in [`references/evidence/free_reply_conditions`](../references/evidence/free_reply_conditions).

## 1. A small binding cost and the freely written reply

**The counterexample you asked for** (`paired_preference_free_failure`). Two pages, three replies; reply 0 is right for the first page, reply 1 for the second, reply 2 is fluent and supported by neither. For any ε between 0 and 1 there is a writer that on each page prefers the page's own reply to the other's with share 1 − ε, gives each right reply less than ε, and makes reply 2 the most probable on both pages. With ε = 0.02: own reply 0.0098, the other page's 0.0002, the unsupported one 0.99. The binding cost is 0.03 bits a page and both free replies are the unsupported one.

**What the paired score leaves out.** The likelihood of the right reply is the mass of the pair times the share of the right one inside it (`free_is_coverage_times_preference`; in bits, coverage cost plus binding cost, which is `Binding.likelihood_splits`). The paired score is the second factor.

* *A sampled reply* is right with probability coverage × preference, exactly. A probability of at least 1 − η needs coverage at least 1 − η and preference at least 1 − η (`free_needs_both`).
* *A reply written by taking the most probable step* is the reference exactly when the reference step leads at every prefix: a strict lead at every prefix is sufficient, and no step above the reference's at any prefix is necessary (`greedy_follows_margin`, `greedy_needs_weak_margin`).

So to your question, prefix margin or coverage: for sampling it is coverage; for the most probable step it is a prefix margin at every step, and coverage implies the margin only in the following two forms. Both are read from the reference prefix, without free generation.

| Observable | Condition | Then | Theorem |
|---|---|---|---|
| Complete likelihood of the reference | above one half (the whole reply costs less than one bit) | the writer writes it | `majority_leads`, `greedy_writes_majority` |
| Step deficits along the reference, Σ (1 − mass of the reference step) | sum below one half | the writer writes it; a sampled reply is the reference with probability at least 1 − Σ | `prob_ge_one_sub_deficit`, `greedy_writes_small_deficit` |

Mass pooled over several right replies does not do it: two right replies that part at the first step with 0.3 each lose that step to a wrong one with 0.4.

**Routes that write the same surface.** The same arithmetic one level down (`alias_split_loses_greedy`): copy 0.3 and spelling 0.3 of the same word against one rival route with 0.4. The step has to be chosen among surfaces after pooling the routes; pooled masses are a distribution (`pooled_sum`) and no route exceeds its surface (`route_le_pooled`), so every statement above holds for the writer over surfaces. At a position where the two pages differ, with `p` the pooled mass of the page's own word and `p'` that of the exchanged word:

* if `2p + p' > 1` and `p > p'`, the own word leads every surface (`witness_leads_of_coverage`);
* if `2p + p' ≤ 1`, the rest of the mass on one surface is at least `p` (`third_can_outrank`): a right preference does not make the word lead.

**Measured on your 208 positions** ([`coverage.json`](../references/evidence/free_reply_conditions/coverage.json), [`scripts/coverage_at_decisive_words.py`](../scripts/coverage_at_decisive_words.py), from the pooled log-probabilities in your `conditional_word_witness/result.json`):

| At the first occurrence of the decisive word, correct prefix supplied | Ordinary | Evidence-trained |
|---|---:|---:|
| Own word preferred to the exchanged word | 81/104 | 86/104 |
| Binding cost where the preference is right, bits | 0.107 | 0.096 |
| Coverage cost where the preference is right, bits | 3.03 | 3.15 |
| Median mass of the pair together | 0.147 | 0.105 |
| `2p + p' > 1`: leads by the theorem | 10 | 12 |
| Leads by the theorem and outranked by your bound | 0 | 0 |
| Preference right and provably outranked by a third output | 37 | 41 |

Where these writers prefer the right word, binding costs a tenth of a bit and coverage three bits: the pair together holds about a tenth of the mass. At these positions the writers do not fail to bind; they put the mass on outputs that are neither word.

**A rule for the million-pair writer.** At every evaluation on held source exchanges, report three numbers over pooled surfaces: the binding cost at the decisive positions, the coverage cost there, and the sum of step deficits along each reference. Then:

1. the number of held pairs whose two deficit sums are both below one half is a lower bound on the number of pairs written exactly on both pages by the most-probable-step writer (theorem; a pair that violates it is a bug in pooling or decoding);
2. a pair is written exactly on both pages only if no surface beats the reference step anywhere on either page (theorem; the count of such pairs is an upper bound);
3. longer training is warranted while the coverage cost is falling. A falling binding cost with a flat coverage cost predicts no change in the free replies.

None of this credits a right reply that is not the reference. The bounds are one-sided for paraphrase, and only free generation with a reader settles it.

## 2. A teacher that makes the same error everywhere

**What cannot be seen from inside.** A writer that matches the teacher is wrong wherever the teacher is (`fitted_writer_keeps_error`), and a likelihood that has learned the teacher prefers the teacher's target to every other reply, a corrected one included (`imitator_prefers_teacher`). "He was became an articled clerk" is rewarded by exact match and by the paired likelihood alike. More examples of the same rule make this worse, not better: the error is a function of the source, so it is the mode.

**The assumption that breaks it** is a judge whose errors do not follow the teacher's rule. If the judge errs at rate `j` independently of the teacher's rate `e`, the two disagree at rate `d = e(1 − j) + j(1 − e)`, and `e = (d − j)/(1 − 2j)` (`teacher_error_from_disagreement`); a judge that does not err disagrees exactly as often as the teacher errs (`sure_judge_disagreement`).

**What has to be annotated.** The errors are functions of the rule, so the unit is the rule type (DiscoFuse labels each example with its discourse type and connective). A random sample from each type with the two verdicts you already use (two grammatical sentences; meaning preserved). A clean sample of `n` bounds the type's error rate below `3/n` at the usual level (`clean_sample_rule`): 60 clean examples for 5%. Your review of 68 says the overall rate is far from small (39 of 68 not grammatical, 26 of 68 with meaning lost), so the first use of the annotation is to drop rule types, not to certify the corpus.

**The observable test on natural writing, run here with the judge I have.** The committed English count model (`models/reader_en`, WikiText-2, no sight of DiscoFuse) scored each of your 68 reviewed replies and its natural source character by character ([`natural_judge.json`](../references/evidence/free_reply_conditions/natural_judge.json), [`scripts/judge_rule_made_targets.py`](../scripts/judge_rule_made_targets.py)). The chance that a reply judged ungrammatical is costlier, relative to its source, than a reply judged grammatical:

| Statistic of the reply minus the same of its source | Grammar | Meaning |
|---|---:|---:|
| Mean bits a character | 0.59 | 0.42 |
| Costliest stretch of 12 characters | 0.55 | 0.50 |
| Costliest character | 0.48 | 0.49 |

A random labelling of the same sizes gives 0.39 to 0.61. This judge does not see these errors. The assumption fails for a character count model, and I would not trust any automatic filter until a judge clears this panel well above 0.61. A network trained on natural English is the next candidate and is on your side; the same script takes any per-character or per-token scorer.

**The way out that needs no judge.** DiscoFuse's natural side is the fused sentence; the rules made the split. Training toward the split teaches the rule's English. Two changes keep the corpus and remove the problem at its source:

* use rule-made text as *source pages* only, and natural text as targets (the fusion direction: two rule-made sentences in, the natural sentence out). The target error rate is then that of people;
* for the two-sentence explanations the product needs, take targets that people wrote as two sentences: adjacent sentence pairs from Wikipedia whose second sentence begins with a pronoun or a repeated subject, with the article's lead as the page. Twins by exchanging word images work on these unchanged.

My stage-2 proposal in the earlier note used the rule-made splits as targets. I withdraw that part: rule-made targets are a curriculum for stages 0 and 1 at most, gated by the clean-sample rule per type.

## 3. A witness for the subject

**The model.** Three things decide a clause of the reply: its subject `S`, the relation `R` it states, and whether the certainty marker `Q` applies to it. The later fragment on the page, "Traditionally considered to be named after …", shows `R` and that a marker is present. It does not show `S`. Two readings of the page (the subject is the headword; the subject is that of the sentence before) show the same fragment.

**What a further thing seen can do** (`a v` and `b v` are the masses of the two readings together with value `v` of the thing seen):

* it never lowers the best possible score (`witness_never_hurts`);
* it raises it exactly when it sometimes changes the decision: some value under which the first reading is the more probable and some under which the second is (`witness_helps_iff`);
* it makes the reading certain exactly when no value occurs under both readings (`witness_resolves_iff`);
* a thing whose value says nothing of the reading adds nothing (`uninformative_witness_adds_nothing`).

**Conditions under which acquiring a subject witness resolves a pair that was indistinguishable.**

1. It differs on the pair. In a dictionary entry the cheap witness is where the fragment stands: a subjectless fragment inside the etymology of an entry predicates of the headword. That is a claim about the books and is checked by counting: mark, for every later subjectless fragment in the 46 training answers and the 24 fresh families, whether its subject is the headword.
2. It is inside what the writer is given. With selected evidence the headword cell and the fragment's place in the entry are outside the selection. No reader of the selection alone can then beat the larger of the two prior masses, whatever it has learned.
3. It is used where the subject is written. This is the premise `Follows` of `Binding.lean` for the subject field: change the witness, and the subject of that clause changes and nothing else does.

The scope of the marker is the same question for `Q`: the marker belongs to the clause whose finite verb it precedes, and in the reply it must stand in the clause that states `R`. One "possibly" on two facts has two placements (`Binding.placements_count`).

**A prospective free-answer test.** New source families of the pattern that failed (a complete sentence about one origin, then a qualified subjectless fragment), 24 of them, the writer frozen.

| | What is varied | Conditions |
|---|---|---|
| Evidence | what the writer is given | the selected passage; the selected passage with the headword cell and the fragment's place in the entry; the whole page |
| Subject twin | the headword image is exchanged for another headword | the right subject changes; the selected passage does not |
| Scope twin | the fragment is moved to follow a different sentence | the clause the marker belongs to changes |

Endpoints, by masked readers on free replies: subject right; marker in the right clause; both; grammatical and standalone.

Predictions, written before any such page is made:

* selected passage alone: on every subject-twin pair whose selected passage is the same image on both twins, the writer writes the same reply twice, so **no pair has both subjects right** (this one is a theorem, not a forecast);
* with the witness added: if both subjects are right on at least 18 of 24 pairs, the missing piece was evidence; if the count stays near that of the selected passage, the evidence is there and the writer does not use it (condition 3), and the remedy is field supervision at the subject position;
* the whole page: at least as many subjects right as the selected passage (`witness_never_hurts` is about the best possible score; a fall below would be a writer that is distracted by more page, which is worth knowing).

## 4. E66b: the two sensitivities you asked for

[`scripts/e66b_assemble.py`](../scripts/e66b_assemble.py) keeps the registered reading unchanged and adds:

* `--drop-dev-tail 36 --drop-test-head 38`: the same reading without the tokens of the document that lies across the cut, under `without_shared_document`;
* `time_to_quality`: for each quality level, the seconds of the plain network, of joining afterwards and of training beside, each with and without the seconds of the memory's pass. A level not reached inside the budget is reported as `reached: false` with the budget, never as a number.

## 5. The long runs

The owner has asked that long training, on every dataset there is, be yours, and that I keep to theory and design. This machine cannot hold it in any case: 14 GB, and it restarted three times this evening. Two runs, in the order they can start.

**The learner over all the text there is** (CPU and memory of the workstation; days to weeks; can run while the card trains). The counting learner with the learned field read 298.8 million tokens here in 8 CPU-hours and 9.9 GB, at 2.826 bits a character against 2.335 for MiniMind, and its gain was not fading at the end of the text (E74). What it does with more text and more memory is the scaling law the efficiency claim rests on, and its final state is the project's largest model. The run: the same learner, with whatever E76 to E78 add (E77 and E78 finish tonight), at two table sizes, over MiniMind's whole file by the hash rule of E66b, then over every Chinese and English text you have, with a frozen read of the held-out tokens at every doubling of text.

**The map of quality against computation** (the card, after E66b; days). Networks of four sizes, each alone and joined with the frozen memory at every evaluation, on the same split. It uses the E66b trainer as it is (`--hidden`, `--layers`, `--hours`). If E66b setting A shows that training beside and joining afterwards agree within 0.02, the map needs no arms trained beside and takes half the time.

I will register both with predictions and send the learner's script (resumable, one command) in the next note, after E77 and E78 are frozen. To write the protocol I need from you:

* memory and cores of the workstation, and whether a CPU job may run for days beside the card;
* which Chinese and English texts are on its disk or may be fetched (MiniMind's larger files, Chinese Wikipedia, English Wikipedia, anything else), with their licences.

## 6. For the record: what the same week's theory says about your writers

[`Operators.lean`](../formal/ilm_theory/IlmTheory/Operators.lean) is written for the owner's question (what structure the text has and how to hold it), and two of its results bear on the writers:

* a score that is a sum of one term for each past sign gives the two histories in which two signs agree the same total as the two in which they differ (`additive_cannot_read_agreement`). A superposed field read by one linear unit is such a sum. Binding is an agreement between two positions;
* a field in which every sign multiplies what was there by a keep of its own reads any table between an earlier and a later sign whose rank is at most the number of kept numbers, at any distance (`gates_read_interaction`, `gates_read_interaction_at_distance`, `gates_read_any_pair_table`), and a keep of zero closes what came before (`gate_zero_closes`).

A measurement of how much of this the text asks for, by distance, is running and will be in `references/evidence/interactions_by_distance`.
