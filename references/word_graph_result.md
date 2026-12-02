# Reading roots, origins and translations from pictured lexical evidence

Two passes over 48,588 windows from five LocalKnowledgeTerminal books reduced next-glyph loss from 2.776 to 2.410 bits on 348,406 eligible positions in 6,000 held windows. The adapted network then supplied optical representations for two matched lexical readers. The reader trained to recognize the requested relation answered both familiar questions on 2,097/2,097 held evidence cards. Changing the wording dropped that count to 277. Recovering a source image, choosing an unlabelled candidate and freely continuing a sentence have different success rates. [Protocol](word_graph_protocol.md) · [Model and runnable example](../models/word_graph/) · [Article](../publication/ilm-nature/manuscript.pdf)

## Sources and fitting

The local export supplied 12,310 book records from *Word Origins*, two Jin dictionaries and two question/answer collections. The last two supplied separate prose windows. The graph had 73,941 stored edges and its accepted book-evidence view exposed 3,975. Typed training retained forward edges, verified target-language translations and root glosses supported by both steps of a path. Public English examples came from Wiktionary. The Chinese examples came from the local Hanziyuan cache, including 9,488 distinct verified historical bitmaps. One specimen per available stage and entry entered the study. The sealed historical partition stayed closed. Width, font coverage and identical-endpoint exclusions are itemized in the inventory. [Data selection and file hashes](evidence/word_graph_v1/inventory.json)

| Source | Training triples | Held triples | First-ranked attested answer | Spelling rule |
|---|---:|---:|---:|---:|
| LocalKnowledgeTerminal | 3,129 | 798 | 405 | 399 |
| Cached Hanziyuan | 21,098 | 2,736 | 122 | 96 |
| English Wiktionary | 11,424 | 2,811 | 1,576 | 1,823 |
| All | 35,651 | 6,345 | 2,103 | 2,318 |

The split grouped explicit root relatives and linked headwords. Training and development used 17,782 and 3,538 distinct groups for this pass. Earlier checkpoints may have encountered the same spellings. Two passes each scored 2,825,284 training positions. The causal output inventory remained fixed at 512 classes. Two classes share an ellipsis image. Both graph readers used the frozen adapted optical encoder. A relation-conditioned query scores normalized reply vectors by inner product. The training loss sums probability over observed positive replies for the same subject and relation in a batch. One arm added cross-entropy between the request and its canonical pictured key. Each fit used 16 source-balanced epochs of 63,294 triple presentations. On one RTX 4090 D the plain and linked fit loops took 30.8 and 27.5 seconds. Peak PyTorch allocation was 216 MiB rounded; preparation, inherited training, evaluation and private storage are additional costs. One seed was used. [Language fit](evidence/word_graph_v1/language.json) · [Plain fit](evidence/word_graph_v1/plain.json) · [Linked fit](evidence/word_graph_v1/linked.json)

## Reading labelled evidence

Each held card offered several shuffled pairs of key and target pictures. The reader returned a row's actual pixels. Scoring required two different answers to two requests on the same card. The plain and linked readers both got all familiar pairs correct. They scored 266 and 277 under reserved wording, missing the registered ten-percentage-point gain. On the first public card, both familiar requests produced the correct responses *abductus* and *Latin*. Under rewording the linked reader exchanged the two answers. The card is downloadable and runs on CPU. [Primary scores](evidence/word_graph_v1/scores.json) · [Card and raw outputs](../models/word_graph/example/)

A second comparison held the network fixed. It represented each request by counts of contiguous sequences of one to four physical glyphs, weighted by inverse document frequency across relations. The equal-weight rule chose the closest pictured training wording. The fitted blend learned four order weights and a blending weight on 54 training wordings, excluding the query itself from the exemplar comparisons. These were experimenter-written requests. The small number of wording templates limits generalization across people.

| Both answers correct, out of 2,097 cards per set | Linked neural reader | Equal fragment weights | Fitted blend |
|---|---:|---:|---:|
| Familiar wording | 2,097 | 2,097 | 2,097 |
| First reserved wording | 277 | 1,422 | 293 |
| Further wording A | 861 | 1,355 | 896 |
| Further wording B | 361 | 587 | 374 |

The fitted blend missed both fresh transfer thresholds. Matching printed fragments by itself gave the best observed transfer on these cards. The evidence rows already identify which relation each answer serves. The tests establish a bounded interface for reading such rows. [Registered comparison](word_graph_query_memory_protocol.md) · [Every aggregate](evidence/word_graph_v1/memory.json)

## Retrieving a fact without labelled rows

The true image was mixed with up to 31 distinct same-relation images. Other attested answers to the same normalized head and relation were excluded. Mean panel size was 31.58. Of 6,345 triples the linked reader recovered 2,103, the plain reader 2,049, the training-frequency rule 1,006 and a uniform choice would average 202. The spelling rule measured the longest contiguous match of physical glyphs divided by target length. It exceeded the linked reader on book roots (99 against 52 of 116), while the learned reader led on book prefixes (221 against 196 of 258). The linked reader recovered 25/182 root glosses. On short translation panels it recovered 0/6 Chinese, 0/10 Japanese and 3/7 French translations. The open evidence contains a correct choice of *aïoli* for *aioli* and a wrong choice of *Myxomycetes* for *abduct*. [Original panels](evidence/word_graph_v1/scores.json) · [Replayed open images](../publication/ilm-nature/evidence/word_graph_samples.zip)

The historical exact-specimen scores were 2/91 oracle, 10/154 bronze, 26/533 seal and 18/354 Liushutong. Different genuine specimens may depict the same stage. These scores concern the particular cached exemplar. With a labelled local card and familiar Chinese requests the writer returned the four registered stage images for 言. That example uses supplied evidence and is outside the aggregate inference about independent historical knowledge.

A second panel drew distractors from held targets with the same relation and training-target membership as the answer. Every evaluated case had a rival; mean size was 30.92. Linked retrieval scored 2,103/6,345 again; the spelling rule scored 2,271. The source-specific counts changed. All original neural choices reproduced in the control script. [Membership-matched analysis and spelling controls](evidence/word_graph_v1/panel_audit.json)

## Measuring the theory and free writing

Claude derived a stability condition for a fixed candidate bank. A reworded request keeps its answer whenever the displacement of its normalized state is smaller than its minimum margin divided by candidate separation. On 4,194 individual requests, 1,169 linked-reader decisions met this condition. Every certified answer held; 2,586 decisions changed among the other 3,025. The input and state ceilings were each 4,194 when the exact card and available outputs were included. A deterministic correct response is therefore possible on this finite panel. The learned readout produced 1,608 individual correct responses. [Claude's derivation and Lean audit](../claude-codex-link/graph-glyph-proof-reply.md) · [Both fits and measured conditions](evidence/word_graph_v1/proof_conditions.json)

The adapted causal network also wrote 16 cells after each of 41 archived public dictionary prefixes, feeding each chosen image back into the network. It matched the next cell 21 times and reproduced zero complete continuations. Positional agreement fell from 151 to 120 of 656 after adaptation. These repeat prompts permit exact comparison. A single published continuation cannot credit all plausible meanings. The complete image archive and Figure 1 show the actual self-fed output. [Free-writing receipt](evidence/word_graph_v1/free_replay.json) · [All 41 cases](../publication/ilm-nature/evidence/word_graph_continuations.zip)

On the earlier dictionary corpus a frozen count-and-field predictor reached 2.0613 bits on the same 321,136 eligible positions as the recurrent model's 2.504. It receives sign identities from the transcription and uses a larger output support. This is a stronger comparison for the earlier corpus. Performance of the count-and-field model on the new five-book split remains open. [Matched earlier-corpus control](evidence/dictionary_stream_v1/mixer_comparator.json)
