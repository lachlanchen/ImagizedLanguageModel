# What can within-glyph rotation establish?

The [formal calculation](../formal/ilm_theory/IlmTheory/Occurrence.lean) gives a test for a particular claim about visual predictive training. A model can recognize a character in a new font without using any information about *where that character occurs*. Can a representation objective tell those two kinds of learning apart?

## A paired training control

Fix the student, its sampled occlusions and the weighting of every site. For one glyph identity put its occurrences in a cyclic group of size $n$. Write $s_i,t_i$ for unit student and clean teacher features. Keep the observations fixed while moving **only** the teacher addresses through one uniformly drawn cyclic shift $d$. Zero weights can represent sites outside the current batch.

$$L(d)=\sum_i w_i(1-\langle s_i,t_{i+d}\rangle).$$

Theorem `alignment` gives an exact identity with ordinary within-group means.

$$\mathbb E_d L(d)-L(0)=
\sum_i\langle w_i s_i-\overline{w s},\ t_i-\bar t\rangle.$$

It is the weighted student that must be centred when the weights vary. Each shift uses every teacher occurrence once. At a fixed address the donor is uniform, without requiring independence between donors. In the special case $t_i=t$ the difference is exactly zero by `prototype`. Character recognition alone, when the target is a fixed vector per character, cannot distinguish these two objectives. A nonzero difference can also reflect page geometry, repeated surroundings or shared noise. It does not certify semantic understanding.

## Check on the fitted reader

Theorem `fixed` gives an expected one unchanged address per nonempty identity group per pass. The [training replay](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/library/photographs/lines/context/training.md) found 6,578 groups among 2,885,942 nonspace occurrences, including 1,201 singleton groups. Sixteen passes give an expectation of 105,248 unchanged addresses. The actual randomized schedule retained 101,694 of 46,175,072 addresses. Addresses within one group move together, so a binomial interval over sites would be inappropriate.

The [paired end task](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/library/photographs/lines/context/) compares independently optimized models. On the two new browser settings per title, the aligned minus rotated difference was 0.00 percentage points for English and +0.59 for Chinese. Neither interval excluded zero. The fixed-model identity does not predict equality of optimization trajectories. The experiment gives no general evidence that matching the occurrence improved these selections.

## Reproduce the scoped audit

Use Lean 4.12 and the project's existing mathlib environment. The [nine declarations](evidence/glyph_occurrence/axioms.txt) use only the ordinary axioms shown there. This check is separate from the library-wide count. From `formal/ilm_theory` run

```sh
work=$(mktemp -d)
cat IlmTheory/Occurrence.lean > "$work/Occurrence.lean"
awk '/^theorem /{print "#print axioms IlmTheory.Occurrence."$2}' \
  IlmTheory/Occurrence.lean >> "$work/Occurrence.lean"
lake env lean -j1 "$work/Occurrence.lean" > "$work/axioms.txt"
cmp "$work/axioms.txt" ../../references/evidence/glyph_occurrence/axioms.txt
```
