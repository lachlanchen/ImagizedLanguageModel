# Equal pictures, unequal groups

A writer that paints one of 37,729 distinct glyphs can use an ordinary softmax, one row per picture. A smaller [alternative](../RadialSpacesLearning/radial/glyph_law.py) has 256 direct pictures and 147 more groups. Of the latter, 146 contain 256 pictures each and one contains 97. Counting each direct picture as a group of one gives 403 roots. An uncorrected, uniform law on roots would give a direct picture **256 times** the chance of a member of a full row.

## The law of the drawing

For a root $g$ with $n_g$ valid pictures, let $b_g$ be its score before correcting for size. Let $u_{gi}$ be the local scores. The drawing probability, conditional on choosing to draw, is

$$
p_{gi}=\frac{n_g e^{b_g}}{\sum_h n_h e^{b_h}}
        \frac{e^{u_{gi}}}{\sum_j e^{u_{gj}}}.
$$

There is one equally valid flat score per picture,

$$
s_{gi}=b_g+u_{gi}-\log\left(\frac{1}{n_g}\sum_j e^{u_{gj}}\right).
$$

Summing $\exp s_{gi}$ over a group leaves $n_g\exp b_g$. Subtracting the mean of all the flat scores preserves the distribution. These centred scores are coordinates on the equal-distance simplex with vertices $e_i-\mathbf 1/N$ for $N$ pictures. They require no explicit $N$ by $N$ matrix. Equal bare root scores and constant local rows give exactly $1/N$ per picture, including in the shorter group. This neutrality is a property of the scoring rule. A learned or randomly initialized conditional score need not be constant.

For **any** strictly positive distribution $p$, set $u_{gi}=\log p_{gi}$ and $b_g=\log(\sum_i p_{gi}/n_g)$. Then $s_{gi}=\log p_{gi}$. Partitioning the outcomes alone loses no such distribution. A code assigned to a picture and a spelling read from its output serve different purposes. If two Unicode strings have the same picture, the visual law alone cannot distinguish them.

## Where the parameter saving has a cost

The model ties the local readout across groups. For $u_{gi}=w_i^\top z_g$, every ratio against member 0 obeys $\log(p_{gi}/p_{g0})=(w_i-w_0)^\top z_g$. Hence any linear dependence among the differences of shared rows imposes that same constraint on the log ratios for every full group, even if different neural networks supply the features. With 112 axes the 255 ratios have at least 143 independent linear constraints for a fixed readout. A different root probability cannot repair them. The inverse construction above uses unrestricted logits. It does not prove universal approximation by this small network.

The root, projection, gains, offsets and shared readout use
$403\cdot256+256\cdot112+2\cdot147\cdot112+112\cdot256=193{,}440$
learned parameters. The dense head uses $37{,}729\cdot256=9{,}658{,}624$.
The [training comparison](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/design.md) keeps the common writer body. It changes both the factorization and the tying. The full writer shrinks from 64,148,422 to 54,683,238 parameters. Each retains the same picture bank and needs an input camera. Counting the readout alone substantially overstates the reduction in deployment cost.

## Exact search in real arithmetic

Every member is bounded above by its root mass. Given a feasible incumbent, dropping groups **strictly** below its mass preserves the complete set of global maximizers. Conversely, any retained maximum at least as good as the incumbent is a global maximum. Keeping equalities matters for a deterministic first-address tie rule. Certification of the probability law in real arithmetic says nothing about how a kernel computes nearly equal scores. The [search test](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/reentry/search.md) compares the actual decisions with full enumeration in both single and double precision.

The [Lean source](../formal/ilm_theory/IlmTheory/GlyphLaw.lean) and [axiom record](evidence/glyph_law_proof/axioms.txt) cover 20 results, including normalization, neutral scores, the inverse, the shared constraint, both search directions and the split negative log likelihood. The check used Lean 4.12 on this module alone. To reproduce it from the prepared Lean project, run the two commands below.

```bash
cd formal/ilm_theory
(cat IlmTheory/GlyphLaw.lean; awk '/^theorem /{print "#print axioms IlmTheory.GlyphLaw."$2}' IlmTheory/GlyphLaw.lean) | lake env lean -j1 --stdin
```
