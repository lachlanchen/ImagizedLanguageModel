# When an article points to another article

[Kernel-checked statements](../formal/ilm_theory/IlmTheory/EvidencePairs.lean) · [Axiom audit](evidence/evidence_pairs/axioms.txt) · [Pair model](../RadialSpacesLearning/equisymbol/evidence_pair.py) · [Training population and decision](../RadialSpacesLearning/evidence/stream-v1/reading-across-pages/indistinguishability.md)

A reader receives a pictured question and a collection of articles, each with a heading and a body. It must select two articles before opening their full contents. One way to save work is to condense each article separately. The cost of that choice depends on which distinctions survive compression.

## A bound for each question

Write $u_i$ for the 96 individual measurements on article $i$ and $v_{ij}$ for the 96 directed measurements on its relation to article $j$. The joint index scores an unordered pair by averaging the same learned function on $(u_i,u_j,v_{ij})$ and $(u_j,u_i,v_{ji})$. The individual model sets both $v$ vectors to zero. This allows nonlinear interactions between individual summaries in both models.

Two candidates with identical inputs up to interchanging the two directions have identical scores for **every** setting of the weights. If $k$ candidate pairs share the target's inputs, its probability under a softmax is at most $1/k$ and its loss is at least $\log k$ nats. Indeed, the common probability times $k$ is the mass of a sub-event. A strict win requires $k=1$. These claims hold for each specific item. A deterministic rule using document order can select the correct member of a tie. Its ordinary top-one accuracy need not satisfy the probability bound.

The two directions must move together. Sorting the two headings and the two edge records independently loses which measurements went with which heading. The [implementation](../RadialSpacesLearning/research/reading_across_pages/separation.py) sorts the two concatenated records, one for each end, and compares every input byte. It also checks floating-point scores, where a change of execution order could break a tie.

## What extra information is sufficient?

Consider a collection of $n\ge4$ different unencoded marks, one distinct heading per document. Each body contains the heading of the next document in a directed cycle. The question shows the heading of document zero. Fix its predecessor. Across $n-2$ copies of the task vary which remaining document immediately follows zero. The answer is the pair comprising zero and its successor.

The single-article statistics used in this index record the appearance of zero in one title and the predecessor's body. Each title occurs in exactly one other body. All higher run widths vanish. Every individual row is identical **across the tasks**, even if the model uses the whole array of rows and their absolute positions. Each task needs a distinct answer. Summing the probabilities the model assigns to these different answers gives at most one, so its mean probability of success on a uniform draw is at most $1/(n-2)$. This bound is attainable by guessing one fixed successor. It concerns this particular compression of a page. A representation that preserves which other heading occurs in its body could distinguish the tasks.

The first individual coordinate $a_i$ tells whether the question is the heading of $i$. The third directed coordinate $e_{ij}$ tells whether the heading of $i$ occurs in the body of $j$ and is absent from the question. The symmetric score

$$2(a_i+a_j)+e_{ij}+e_{ji}$$

gives three to the correct pair and at most two elsewhere. The edge back to the queried title is excluded by construction. A simultaneous error of size $\varepsilon$ in every input coordinate changes a score by at most $6\varepsilon$. Thus $12\varepsilon<1$ preserves the unique choice.

The network can realize this rule using two channels per hidden layer. For a symmetric normal CDF $\Phi$, the activation $g(x)=x\Phi(x)$ obeys $g(x)-g(-x)=x$. Apply opposite weights and then take the difference. Use that construction to transport $a_i$ and then score each direction by $2(a_i+a_j+e_{ij})$. Both directions receive the same weights. The cycle tests use the actual optical feature kernel, the normal production layer shapes and synthetic weights constructed only for this proof. The real measurements use the two trained checkpoints unchanged.

The Lean audit checks the algebraic implication from equal records, the mass and loss bounds, the uniform guessing inequality, the activation identity given CDF symmetry and the robust separation inequalities. The tests check the optical construction at every supported size from four to sixteen. Neither establishes how often the situation arises in books or whether the trained model uses it.
