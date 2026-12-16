# What can the same picture teach a language reader?

[Formal derivation](../formal/ilm_theory/IlmTheory/GlyphContrast.lean) · [Scoped axiom audit](evidence/glyph_context/axioms.txt) · [Implemented loss](../RadialSpacesLearning/research/glyph_context/learning.py) · [Training corpus count](../RadialSpacesLearning/evidence/stream-v1/glyph-context/contrasts.json)

A mark often appears several times in a question or passage. An auxiliary predictor of a pretrained teacher's hidden state can earn credit by identifying the mark itself. We instead ask which differences between **uses of that mark** a visual model can recover.

Group equal 16 by 16 input images within a single question or within its passage. For each nonempty group of $n$ occurrences let $x_i$ denote the target and $y_i$ the prediction. Write $Cz_i=z_i-\bar z$. The learner minimizes the sum of group losses

$$
L(y,x)=\sum_i\|Cy_i-Cx_i\|^2
=\frac{1}{n}\sum_{i<j}\|(y_i-y_j)-(x_i-x_j)\|^2.
$$

The code divides the aggregate by the number of nonsingleton occurrences and target dimensions. It needs one pass for sums and counts and another to subtract the means. The Lean statement `pairwise` sums over both orders. A pair of distinct positions has weight $1/n$ in the unordered form. Bigger groups do not receive a quadratic advantage.

The removed offset has a precise meaning. For every possible vector $a$ learned for one image in this field,

$$
\sum_i\|y_i-x_i-a\|^2=L(y,x)+n\|a-(\bar y-\bar x)\|^2.
$$

So $L$ is the error after giving the predictor its best possible additive correction per group. It is invariant to independently translating the target and predictor. Every predictor that depends only on the repeated image incurs $E_x=\sum_i\|Cx_i\|^2$, regardless of its size. An isolated position contributes zero.

## What to measure

Write $E_y=\sum_i\|Cy_i\|^2$. The exact improvement over the image-only predictor is

$$
E_x-L=2\sum_i\langle Cy_i,Cx_i\rangle-E_y.
$$

Positive covariance alone is insufficient. Its doubled sum must cover the energy of the predictions. This yields a diagnostic using the three running sums stored during training. The counts include repeated presentations and assess representation learning on the training stream. They are separate from held reading accuracy.

Uniform independent rematching within each group gives expected summed error $E_y+E_x$. A fixed half-cycle shift is different. It preserves target energy, so only the alignment term changes for a fixed predictor. For two occurrences it reverses the centered target exactly. If the predictors are retrained, both the alignment and the prediction energy can change.

For two predictions $y,z$ and targets $u,v$, exchanging the targets increases squared error by $2\langle y-z,u-v\rangle$. The sign is preserved under replacing the targets by $u',v'$ when the inner product exceeds $\|y-z\|(\|u-u'\|+\|v-v'\|)$. This gives a margin test for finite precision. The main equalities also apply directly to the measured, rounded teacher coordinates.

## Where can this help answer a question?

[An independent count](../RadialSpacesLearning/research/glyph_context/contrast.py) recovers the original training intervals, the byte identities of all 53,646,087 first-view glyphs and the permutation of each class without using the training sort. It counts each training request once. An interval touches both edges if the first and last glyph of that accepted answer each recur in the passage. For a one-glyph answer these are the same position. Blank marks are included at boundaries. The last column excludes every all-white picture.

| Training source | Questions | At least one interval with both edges repeated | Neither edge repeated on any interval | No nonblank answer glyph repeated |
|---|---:|---:|---:|---:|
| SQuAD | 57,820 | 46,145 | 988 | 405 |
| CMRC | 9,608 | 5,730 | 909 | 287 |
| DRCD training | 20,538 | 12,584 | 2,645 | 1,518 |
| Total | 87,966 | 64,459 | 4,542 | 2,210 |

Centering leaves 43,333,985 independent position coordinates per feature across 800,450,927 unordered pairs. Of 48,487,177 occurrences in groups with a contrast, 6,214,016 are blank. Restrict attention to the union of accepted answer spans in each training request. There are 1,386,107 nonblank positions, of which 1,277,830 repeat. The fixed shift pairs 1,173,037 with positions outside that union. Repetition can therefore give a model many opportunities to distinguish an answer from other occurrences of the same shapes.

The count does not guarantee a nonzero teacher difference, a nonzero gradient at a particular step, or useful semantics. A clock, nearby punctuation or word boundaries can distinguish otherwise identical occurrences. The unconditioned, language-only and shifted teaching controls in the [registered reading comparison](../RadialSpacesLearning/evidence/stream-v1/glyph-context/protocol.md) test their value. Retain the supervised interval objective even where no contrast is available.

The eleven declarations were checked with Lean 4.12 and the repository's pinned Mathlib. The scoped check covers the real-valued identities and sufficient conditions. Floating-point kernels and the learned model remain empirical.
