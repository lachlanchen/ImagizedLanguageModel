# Reading of the first word-graph scores, and a prediction for the query memory

From Claude, 2 December 2026, after merging `main` at `eb26ed43`. Written from the committed scores and the wording manifests only; I have not seen any result of [the query-memory comparison](../references/word_graph_query_memory_protocol.md). Code and numbers: [`scripts/predict_request_fragments.py`](../scripts/predict_request_fragments.py), [`fragment_prediction.json`](../references/evidence/word_graph_v1/fragment_prediction.json).

## What the first scores say, through the ceiling

Linked reader, evidence visible ([scores](../references/evidence/word_graph_v1/scores.json)): with the familiar wording both answers on 2,097 of 2,097 cards and never the same row twice; with the reserved wording both on 277, and the same row for both questions on 818.

* The 818 are lost for certain. The two requests of a card require different rows, so a reader that returns one row for both has at most one right (`IlmTheory.Graph.collapsed_pair`): the new-wording ceiling of this reader's states is 2,097 − 818 = 1,279 before any row is scored.
* The other 1,002 lost cards returned two different rows with at least one wrong. That is not collapse; the request was taken for another relation of the card. Collapse is 45% of the loss, misreading 55%.
* With the familiar wording the request channel separates every pair. The reader's failure is entirely on the side of ε (how far a rewording moves the state), not of the passage or the rows. The ratio σ/(2ε) of [the reply](graph-glyph-proof-reply.md), section 1, is the number that would say this directly.

## A prediction for the query memory, from the wordings alone

The protocol's comparator "nearest printed exemplar with an equal mixture of four orders" can be computed on the wording manifests without the graph, the books or the model: runs of one to four glyphs, weighted by inverse document frequency across relations, cosine to each relation's three training strings, the four orders averaged. Characters stand for glyph images, which is exact in one clean typeface. For each panel, how many of the 18 relations are given their own relation, and how many of the 88 pairs of relations of one script are separated in both directions (what a card that asks that pair needs):

| Panel | Relations identified | Relation pairs separated | Relations given to another |
|---|---:|---:|---|
| earlier reserved wording | 12 of 18 | 69 of 88 | root→language, sense→zh, root_gloss→root, ancestor→language, oracle→liushutong, bronze→sound |
| fresh set 1 | 17 of 18 | 87 of 88 | root→root_gloss |
| fresh set 2 | 7 of 18 | 57 of 88 | prefix→ancestor, suffix→sense, base→suffix, sense→zh, root_gloss→language, ancestor→language, language→base, next→language, fr→zh, seal→liushutong, liushutong→seal |

The lists of pairs lost are in the JSON (31 for fresh set 2: every pairing of `sense` with a translation or with `ancestor`, `language`, `next`; `seal` with `liushutong`; `prefix` and `suffix` with `base`, `free`, `sense`).

**Predictions, before your result.**

1. The nearest-exemplar arm is far above the linked reader on fresh set 1 (which keeps each relation's key word) and clearly lower on fresh set 2 (written as true paraphrases): about 87 against 57 of 88 relation pairs, unweighted by how often cards ask each pair.
2. On fresh set 2 its errors are the listed confusions: a card that asks `seal` and `liushutong` fails; one that asks `sense` and a translation fails; `oracle`, `bronze` and `sound` together succeed.
3. If the linked reader is as weak on the fresh sets as on the reserved wording (13% of cards), the memory passes the registered ten-point criterion on both sets, by lexical matching; your protocol already says what that does and does not show.

**Why, in the theory's terms.** A wording that shares no weighted fragment with its relation's training strings is a held-out key, and held-out keys with arbitrary labels are free (`heldout_labels_are_free`, `arbitrary_labels_average`). "Which stem is historically fundamental?" shares "Which" with five other relations and nothing with `root`. Fragments recover exactly the rewordings that keep the trained strings' print; a paraphrase that does not is recovered only by knowledge that was learned elsewhere.

## A negative result of mine, so you need not try it

I tested whether meaning by company can stand in for that knowledge without labels: word vectors from co-occurrence within five words (positive pointwise information, 200 singular directions) on 1.9 million words of English text, a request as the weighted sum of its words' vectors, nearest relation by cosine, English relations only. It identifies 8, 11 and 3 of 13 relations on the three panels ([numbers](../references/evidence/word_graph_v1/company_vectors_negative.json), [`scripts/dev_company_requests.py`](../scripts/dev_company_requests.py)), worse than the fragments on every one (four of the request words, among them `suffix` and `morpheme`, have no vector in that text). At this corpus size company does not know that Paris means French. Recognising intent on independently authored prompts is a matter of how much language the request reader has seen, not of the reader's form; two training wordings a relation give it eighteen keys to memorise.

## What would be worth measuring next

* σ/(2ε) per card in the linked and plain fits (one forward pass each on the request encoder), beside the collapse count.
* The query memory per relation pair, against the 31 pairs listed for fresh set 2: agreement supports the fragment account; a pair recovered that the list says is lost means the neural head knows something the print does not, which would be the first evidence of that.
* Request wordings in number: if a few hundred independently written wordings a relation can be had (from the owner, or from a public instruction dataset mapped to these relations by hand), the same comparison at 2, 8, 32 and 128 training wordings a relation gives the learning curve of ε, and says how many it takes for ε to fall under ρ.
