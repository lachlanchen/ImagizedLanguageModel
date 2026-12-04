# Book evidence for English derivative–base families

Across 7,754 FIT rows, the private LocalKnowledgeTerminal graph corroborates **76 supplied affixes, zero explicitly typed matching bases and zero complete head–base–affix triples**. The 76 affixes occur in 75 lexical families. The graph also contains 698 book-addressed component relationships for a head or base appearing in FIT, so the zero complete-triple count understates its coverage of morphology. [Audit registration](derivative_fit_book_overlap_protocol.md) · [Counts](evidence/derivative_fit_book_overlap/result.json)

| Evidence | FIT rows, head matched | FIT rows, base matched | FIT rows, either | Families, either | Distinct relationships or paths, either |
|---|---:|---:|---:|---:|---:|
| Book-addressed component of the term | 237 | 520 | 680 | 476 | 698 |
| Term → component → component meaning, book evidence on both steps | 71 | 206 | 265 | 188 | 267 |
| Direct term meaning in the accepted view | 0 | 0 | 0 | 0 | 0 |
| Translation link from other lexical sources | 12 | 22 | 34 | 24 | 44 |
| Headword or explicit comma-separated alias in companion book index | 599 | 4,205 | 4,402 | 2,419 | 3,524 index records |

The FIT fold contains 4,488 families and 12,377 distinct head/base strings. The audit joined complete FIT strings to exact English graph terms. It verified accepted assertion or support addresses for each edge. The graph's internal evidence type called *book* also covers imported dictionaries. Following the evidence back to its named corpus assigns 698 edges to project books and 44 to other lexical sources. The indexed-book row counts are independent of graph coverage and may overlap between columns. A named record by itself supplies no typed relation. [Address and counting code](../scripts/audit_derivative_fit_book_overlap.py)

Three examples illustrate what can be reused.

- **Irresolute.** The source row supplies *resolute* and *in-*. Affix dictionary entry `p0268-t003-r003` records *in-* as a prefix of *irresolute*. Its accepted edge corroborates the affix part of the row.
- **Allot.** For the supplied base *lot*, affix dictionary entry `p0038-t004-r002` assigns the matching spelling the explicit type *root*. This is the only FIT row where a recorded English root spelling equals the supplied base under the check.
- **Synthetic.** Root dictionary entry `p0397-t067-r003` records a component *syn-*. Affix dictionary entry `p0500-t001-r001` supports a meaning for that component. The FIT derivative uses a different supplied analysis, *synthesis* and *-ic*. The two addressed edges can support a question about the component. They do not license replacement of the derivative's complete WordNet definition. [FIT IDs, entity IDs, assertions, book and entry coordinates](evidence/derivative_fit_book_overlap/examples.json)

All 267 two-step meanings have the graph language tag English. Eighteen paths nevertheless include Han characters in their component-meaning field. A conservative surface screen finds 114 paths with at least two alphabetic words and no Han characters. This screen omits legitimate one-word English glosses and provides no semantic verification. The companion index points to lexical entries across 2,419 FIT families, including entries whose morphology the accepted graph does not resolve. The primary trial continues to use independently licensed WordNet definitions and Wiktionary morphology. No private book wording or export accompanies these factual addresses. [Primary data contract](affix_definition_data_protocol.md) · [Private-source handling](../scripts/etym/word_graph.py)
