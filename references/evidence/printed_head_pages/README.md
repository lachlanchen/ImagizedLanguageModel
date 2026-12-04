# Recovering a four-field page from a printed headword

Across 209 book observations, greedy, beam and pooled reading each reconstructed 137 original derivative input pages byte for byte. Literal analysis reconstructed 89. Each page contains the returned head, base, marked affix and the first indexed WordNet 3.0 definition of that base. Each comparison used the original request's public four-field PNG digest. A crop can serve more than one request, and a head can occur in more than one book. [Receipt and specimen addresses](result.json) · [Observation ledger](rows.jsonl.gz)

| Split and arm | Exact page | Different page | Abstained | Base lookup deferred | Total |
|---|---:|---:|---:|---:|---:|
| DEV, each of greedy, beam and pooled | 61 | 16 | 7 | 2 | 86 |
| DEV, literal | 46 | 11 | 28 | 1 | 86 |
| TEST, each of greedy, beam and pooled | 76 | 27 | 13 | 7 | 123 |
| TEST, literal | 43 | 22 | 53 | 5 | 123 |

The first incorrect greedy page read *once* correctly but chose *ce* and *on-* for its analysis. The original request specifies *one* and *-s*. The next observation, *nonsense*, recovered *sense*, *non-* and the original base definition. These are the first rendered failure and success in the reserved book order. [Returned page for once](examples/787db5d9a253274123c58671b0a51fe9492c563eb9819d74324cd156833e6473.png) · [Returned page for nonsense](examples/3024665c2b072d26039b42083d843a7362ad17673de20535700a2ed4ce0ce998.png)

The lookup excluded all 1,503 distinct held derivative head spellings before accessing a base definition. It queried 138 other distinct predicted bases. Deferred lookups and abstentions yielded no page and remain in the denominator. Exactness measures reconstruction of a writer's **input**. The study scored no generated derivative definition.
