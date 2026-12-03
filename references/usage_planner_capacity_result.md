# Which English glosses can the word-and-frame writer spell?

Of 408 English definitions attached to pictured Chinese usages, **81 admit a construction from the trained word and frame inventories**. The released model chose four of them exactly. Just six of 204 headwords have two attached definitions that the inventory can express. This gives an exact ceiling for reproducing the dictionary wording with the current image writer. A reader may accept a differently worded gloss. [Protocol](usage_planner_capacity_protocol.md) · [Independent exact evaluation](evidence/visual_usage_planner_assessment/exact.json)

| Outcome for one attached definition | Usages |
| --- | ---: |
| No trained word and frame can produce it | 327 |
| A construction exists, but every exact construction uses a different word from the one selected | 73 |
| The selected word could produce the definition with another frame | 4 |
| The emitted pixels reproduce the definition | 4 |

The complete-definition retrieval inventory contains 54 of the attached target strips. The planner can construct 48 of those and 33 additional strips whose complete sequence never occurred as a training gloss. It loses access to six training glosses under its word-and-frame representation. All four exact emissions were complete training glosses. Expanding the repertoire creates a measurable opportunity for new wording, but the learned decisions recovered none of those 33 additional targets. [Model and inventories](../models/visual_usage_planner/README.md) · [Counts](evidence/usage_planner_capacity/result.json)

For a target of (n) tiles there are (n(n+1)/2) nonempty intervals. Choosing one fixes the word and both surrounding strips, so checking membership suffices. The census kept all 85 successful constructions across the 81 expressible targets. A second traversal tried each of the 12,394 observed frames against each target and looked up its residual word among the 6,112 trained word images. It reproduced all 85 addressed witnesses. Both traversals check the same finite output family. Neither gives the generator access to an English attachment at inference. [Executable census](../scripts/measure_usage_planner_capacity.py) · [Per-usage witnesses](evidence/usage_planner_capacity/constructions.jsonl.gz)
