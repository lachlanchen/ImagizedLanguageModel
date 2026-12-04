# Where the Egyptian phrase writer loses exact German wording

Of the 397 sources on which the contextual writer used its nearest-template fallback, **226 lacked coverage by just one Egyptian word position**. Even on the 125 completely covered sources, only six had an attached German wording whose every word appeared on some viable source edge. Three of those six admitted an ordered path spelling the complete wording, and the frozen writer chose one. The source coverage problem and the shortage of German words available on a given source both precede beam selection. [Registered diagnostic](tla_phrase_coverage_protocol.md) · [Frozen counts](evidence/tla_phrase_coverage/result.json)

## Coverage of the Egyptian source

A retained phrase edge covers its entire Egyptian span, including a learned deletion that emits no German words. The minimum bypass count allows an extra one-position step costing one and minimizes the cost of reaching the end. The step locates a gap; it supplies no German material. The table includes every original source. The zero column counts complete learned paths. “No edges” is a subset of the positive-cost columns. [Source-level ledger](evidence/tla_phrase_coverage/rows.jsonl.gz)

| Split and arm | Sources | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | No edges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Development, context | 253 | 63 | 105 | 53 | 17 | 7 | 4 | 3 | 0 | 1 | 12 |
| Development, ink | 253 | 65 | 107 | 50 | 16 | 7 | 5 | 2 | 1 | 0 | 12 |
| Test, context | 269 | 62 | 121 | 57 | 17 | 9 | 2 | 1 | 0 | 0 | 9 |
| Test, ink | 269 | 69 | 115 | 57 | 17 | 9 | 1 | 1 | 0 | 0 | 9 |

At most two bypasses would cover 336/397 contextual fallbacks. Across all 522 sources, the two fitted tables had the same minimum on 503. Context needed more bypasses on nine development and ten test sources, and fewer on zero. Neither arm’s actual fallback reproduced an attached German wording. [Per-source costs, fallback template IDs and frozen output hashes](evidence/tla_phrase_coverage/rows.jsonl.gz)

## Coverage of the German reference

Only **103/522** sources had an attached wording composed entirely of the 16,940 native German word slots in the FIT inventory. Word identity preserves exact tile shapes, attached punctuation and empty slots for additional whitespace. A source with several attached wordings qualifies when at least one entire alternative passes. The “Complete and in FIT” column is the intersection of the two preceding columns. Each subsequent column adds a constraint. For the viable-edge union, the words may come from mutually incompatible paths and may occur in a different order or with insufficient multiplicity.

| Split and arm | All sources | All words in FIT | Complete source path | Complete and in FIT | All words on viable edges | Exact ordered path | Actual exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development, context | 253 | 46 | 63 | 23 | 4 | 3 | 1 |
| Development, ink | 253 | 46 | 65 | 23 | 5 | 3 | 1 |
| Test, context | 269 | 57 | 62 | 21 | 2 | 0 | 0 |
| Test, ink | 269 | 57 | 69 | 21 | 2 | 0 | 0 |

Among the 125 complete contextual graphs, 81 lacked at least one required word in the entire FIT inventory for every attached alternative. A further 38 had a wording inside the FIT inventory but lacked at least one required word on all viable edges of that source. Three passed the word-union check but had no path yielding an attached wording. Two had such a path and emitted another surface. This leaves one source where choosing among paths recovered the attached wording. Changing only the ranking of current complete paths could therefore add at most two exact answers across the 522 sources. This bound applies to attached wording; other German expressions can preserve the meaning. [Earlier path certificate](evidence/tla_phrase_held_capacity/result.json) · [Independent meaning assessment](tla_phrase_assessment_result.md)

## Verification

The recount authenticated the original releases, private target projection, fitted states and previous capacity ledger. It decoded the original input, predicted and target PNGs and inspected both frozen phrase graphs without generating answers. Shortest-path costs agreed with the complement of the maximum disjoint learned span coverage. A separate forward propagation of word sets reproduced the union computed by intersecting forward and backward reachability. An independent ordered-word matcher agreed with the earlier physical path certificates for every alternative. Zero bypass cost agreed with the model’s complete-path flag, and every fallback matched its frozen nearest image and template ID. The fixture also compared both graph algorithms with exhaustive enumeration on 256 small graphs, including silent edges and unreachable suffixes. The real recount took 4.15 seconds on one pinned CPU. [Recount implementation](../scripts/audit_tla_phrase_coverage.py) · [Exhaustive fixture](../tests/test_tla_phrase_coverage.py)
