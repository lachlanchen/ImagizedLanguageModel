# When can changing where the writer points repair a picture answer?

A reader asks two questions about one page. The answers are two unfamiliar illustrations. An answer earns credit only when it contains the requested original picture alone, followed by an ordinary stop. If the question disappears, two equal-width questions can become identical inputs with different correct answers. Even with the question visible, an accurate pointer can fail to produce a complete answer.

## Separate three decisions

Let $s$ include the input, prior feedback and available space. A fixed gate $g$ chooses a drawing, a control, a stop or a request to copy. Only in the last case is an address selector $p$ called. An address is a whole interval. Write $F(s,i)$ for the state after copying interval $i$, with a gate that sees the copied ink. The selector has no other path into $F$ or $g$. Induction on the remaining number of decisions shows that any two selectors share the same observable prefix through the first request for an address. A run that never asks for an address is unchanged.

For a unique one-cell target at $i$, with room for the first copy and at least two decisions left, exact success is equivalent to

$$
  g(s)=\mathrm{copy},\qquad p(s)=i,\qquad
  g(F(s,i))=\mathrm{stop}.
$$

This follows by unfolding two steps. The first and third conditions are independent of the selector. They are also sufficient for **some** selector to succeed on this input, by choosing $i$. If several positions count as the same picture, retain each acceptable interval passing both gates. The proof covers this case too.

In the [decoder](../RadialSpacesLearning/radial/stream_visible_steps.py) the verb wins before the conditional interval score is computed. The [training adapter](../RadialSpacesLearning/equisymbol/quotation.py) restricts gradients to address keys and scores. The [image test](../RadialSpacesLearning/research/score_stream_written_transfer.py) requires an original input mark without controls or other ink. A newly drawn tile has a separate interpretation route. The [registered check](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/quotation/ceiling/protocol.md) tests these premises on the real replies and checks incremental decisions after supplying the correct first picture. A control that inserts the first answer is a diagnostic only.

## Identical pages

Let $A_j$ be the acceptable intervals on request $j$ remaining after the two gate checks, possibly empty. Let $x_j$ identify the full observable input. With $x$ ranging over the observed input classes, the largest count for any unrestricted deterministic selector is

$$
 \sum_x \max_i \left|\{j:x_j=x,\ i\in A_j\}\right|.
$$

On each input the selector must make one choice. Choosing a maximizing interval independently on each class attains this count. The [finite-class ceiling and attainment results](../formal/ilm_theory/IlmTheory/Graph.lean) apply directly with those $A_j$. The class lookup is allowed access to the references for this upper bound. A learned projection can achieve less. In particular, the bound says nothing about its ability to identify the right position on a new page. A change to the gate, feedback, input, precision, or preceding dialogue can also change either feasibility condition.

## Checking the statements

[Quotation.lean](../formal/ilm_theory/IlmTheory/Quotation.lean) proves prefix equality, the two-step criterion, attainability for one input, the extension to repeated pictures and the obstruction for a shared input with conflicting targets. The [seven scoped reports](evidence/quotation_proof/axioms.txt) use only propositional extensionality. From the project root with Lean 4.12 on the path, run

```sh
(cat formal/ilm_theory/IlmTheory/Quotation.lean
 awk '/^theorem / {print "#print axioms IlmTheory.Quotation."$2}' formal/ilm_theory/IlmTheory/Quotation.lean
) | lean -j1 --stdin | cmp - references/evidence/quotation_proof/axioms.txt
```
