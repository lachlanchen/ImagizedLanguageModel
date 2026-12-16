# What does it cost to give a printed mark one spelling?

A writer commits to a picture before an optional interpreter gives it a name. If the interpreter says that a drawing means a particular character, can we print that character in the same face and recover the original drawing? This is a round trip through one font. It does not establish what the author meant.

## When a name preserves the ink

Let $p:C\to G$ print a name and $r:G\to C$ choose an unrestricted reading. Suppose every drawing in $G$ has at least one name, and choose $s(g)$ from the names of $g$. Keep $r(g)$ when $p(r(g))=g$, and use $s(g)$ otherwise.

* Printing the result always recovers $g$.
* If $r(p(c))=c$ then this policy still reads $c$ on $p(c)$. This implication concerns the **same underlying mark**. In translation, a spelling that would print the wrong mark might nevertheless agree with a reference word. The theorem gives no lower bound on translation overlap.
* If $r$ maximizes a scalar score over all names and $s$ maximizes it over the names of $g$, then the result maximizes the score among printable names. This allows ties.

The [Lean proof](../formal/ilm_theory/IlmTheory/PrintCode.lean) gives these statements as `lawful`, `retain_correct` and `lawful_best`. A copied mark with no known name falls outside $G$. The caller can still display, save and reuse its actual pixels.

## Counting the remaining choices

The current [catalogue](../RadialSpacesLearning/models/glyph-stream/lessons/aliases.json) groups names by **byte-identical** $16\times16$ drawings. Among 37,729 drawings, 37,515 have one name each. The remaining 214 comprise 207 pairs, six triples and one set of four names. With fixed catalogue order, an arbitrary choice of one name per group can take

$$
M=2^{207}\cdot 3^6\cdot 4, \qquad 2^{218}<M\leq 2^{219}.
$$

Take groups in increasing drawing address. Represent the chosen name of the first group by $d$ in $[0,m)$, where $m$ is the number of names. If the remainder has rank $a$, encode the whole list as $d+ma$. Division by $m$ recovers $a$ and the remainder recovers $d$. Iterate to reach the empty list of rank zero. The decoder rejects unused integers. The [implementation](../RadialSpacesLearning/equisymbol/printable.py) stores the rank in 28 bytes, least significant byte first.

By induction, legal selections and ranks below $M$ are in bijection. Every lossless fixed-width encoder of **all** selections needs at least $M$ codewords. Thus 219 bits suffice and 218 cannot suffice. This is a worst-case width for a freely chosen table. A specified selection such as “always use the first name” needs no such table. The proof takes the counts as hypotheses. The [compiled record](../RadialSpacesLearning/evidence/stream-v1/page-encoder/writing/glyph-law/spell/printable/encoded.json) records the actual count and byte digest. Its marginal cost excludes the drawings, singleton inverse, name lists, executable code, writer parameters and any reading of copied marks.

## Verification

The [scoped axiom report](evidence/print_code/axioms.txt) covers eleven declarations checked in Lean 4.12. From `formal/ilm_theory`, run

```sh
file=IlmTheory/PrintCode.lean
(cat "$file"
 echo
 awk '/^theorem / {print "#print axioms IlmTheory.PrintCode."$2}' "$file") \
  | lake env lean -j1 --stdin
```

The scope is this file. The historical aggregate proof ledger remains separate.
