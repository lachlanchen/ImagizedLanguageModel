# Where the two-request historical reader loses a pair

The normalized shared reader missed 29 of 36 frame/face pairs. On 22 it selected the same cue for the full history and the single specimen. On the remaining seven it selected distinct cues and at least one was wrong. **Every intended cue gave the exact pixels and stop on all three pages**, including the missing-seal page. The next learning target is the choice of scope and stage from the pictured question. [Preregistered analysis](history_scope_failure_protocol.md) · [Frozen frame-by-frame evidence](evidence/history_scope_failure/decomposition.json)

## Disjoint failures and overlap

A pair succeeds only if both requests receive their exact stopped replies on 言, yuan and the page missing its seal specimen. There are twelve authored frames, each rendered in three faces. All 36 renderings were available. The table places each failed pair at the first applicable stage, starting with a common cue on genuinely different target vectors.

| Language and face | Fragments exact | Common cue | Distinct wrong | Shared exact | Common cue | Distinct wrong |
|---|---:|---:|---:|---:|---:|---:|
| English native | 2 | 4 | 0 | 2 | 3 | 1 |
| English Serif | 1 | 3 | 2 | 0 | 5 | 1 |
| English Mono | 0 | 5 | 1 | 0 | 4 | 2 |
| Chinese native | 0 | 5 | 1 | 2 | 3 | 1 |
| Chinese UKai | 0 | 4 | 2 | 0 | 5 | 1 |
| Chinese UMing | 0 | 4 | 2 | 3 | 2 | 1 |
| **All renderings** | **3** | **25** | **8** | **7** | **22** | **7** |

Both arms use normalized questions. The fourth stage, an exact-pixel or stop failure with the intended cue and no preceding routing failure, had zero cases in every cell. The overlapping flags give more detail. All 22 shared-reader collisions included a failed off-intent choice. The common cue answered only the specimen on 12, only the full history on five, and neither on five. The corresponding fragment counts among its 25 collisions were 12, six and seven. No failure combined an off-intent choice with a physical failure on an intended cue. There were no missed stops. On **each** page shared missed 35 of 72 replies and fragments missed 41 of 72. Totals and the exact flag combinations are recorded for each face. [Detailed counts](evidence/history_scope_failure/decomposition.json)

Shared gained six frame/face pairs and lost two against fragments. At the first gain, en-01/native, fragments chose oracle twice and shared chose full and oracle. At the first loss, en-02/serif, shared chose oracle twice for bronze and full. The other loss, en-06/native, came from answering seal twice for seal and full. Five gains resolved a fragment collision. The remaining gain, zh-04/uming, corrected oracle to seal while preserving the full reply. [Ordered paired changes](evidence/history_scope_failure/decomposition.json)

## What one cue can write

The full and specimen targets had equal pixels on **0/36 pairs on 言, 0/36 on yuan and 0/36 on the missing-seal page**. The empirical frequency of equality on any page was 0/36, or 0/6 within each face. The independent authorship unit is the contrast; the three faces repeat each of the twelve contrasts.

For a deterministic page writer using one common cue, a page with different targets contributes at most one correct reply. A page with identical targets can contribute two. Hence the six-reply ceiling is three plus the number of equal-target pages. Here even an unrestricted common response vector can score at most **3/6 replies, 1/2 complete questions and 0/1 strict pairs** on every contrast. A witnessed cue attained those three maxima on every pair. Independently choosing the intended cue for each question attained **6/6, 2/2 and 1/1** every time. Ten of twelve cue vectors were observed across the four frozen arms. English list and reverse had no archived response; the positive witnesses and the common-cue bound already establish these extrema. [Lean bound](../formal/ilm_theory/IlmTheory/ScopePairs.lean) · [Per-pair witnesses](evidence/history_scope_failure/decomposition.json)

## What one question representation can distinguish

Let $z_i$ be the frozen question representation, $y_i$ its required vector of three stopped images and $W(c)$ the vector produced by one cue. There exists a single readout $g$ satisfying $W(g(z_i))=y_i$ for every request exactly when (1) every $y_i$ is realized by some cue and (2) $z_i=z_j$ implies $y_i=y_j$. Necessity follows by applying the same deterministic maps. For sufficiency, select one representative request for each observed state and a cue realizing its vector. Condition (2) makes that choice valid for every request in the state. Realizability requires one cue to work across all three pages. [Machine-checked criterion](../formal/ilm_theory/IlmTheory/ScopePairs.lean)

The following ceilings allow one consistent reassignment of cues across the entire finite panel. The question and pair maxima are optimized separately. Two pair constraints conflict when they require different target vectors from the same state. A maximum compatible set yields the exact pair ceiling, with an explicit readout that attains it. An independent test enumerated the target choices for each state and recovered all pooled and face-specific maxima.

| State available to the reassignment | Distinct states | Observed exact questions / 72 | Maximum exact questions / 72 | Observed strict pairs / 36 | Maximum strict pairs / 36 |
|---|---:|---:|---:|---:|---:|
| Normalized fragments' chosen cue | 10 | 31 | 39 | 3 | 7 |
| Normalized shared reader's chosen cue | 9 | 37 | 41 | 7 | 10 |
| Original question pixels | 72 | — | 72 | — | 36 |

A common choice by shared within 22 pairs already precludes recovering those 22 from the chosen cue alone. Requiring the reassignment to agree across frames tightens the remaining ceiling from 14 pairs to 10. For fragments the corresponding ceiling tightens from 11 to seven. All 72 input images are distinct and each target vector has a witnessed cue. The 36/36 pixel-keyed lookup is constructed using these known targets. The archive does not record the pre-choice normalized feature vectors. For any complete upstream state from which the recorded cue is deterministic, a lookup can reproduce the cue-level reassignment. This brackets its strict-pair ceiling between 10 and 36 for shared and between seven and 36 for fragments. Equal chosen cues alone leave the upstream state equality unresolved. Neither the lookup nor the zero observed target-equality frequency estimates population Bayes error. [Readout witnesses and per-face ceilings](evidence/history_scope_failure/decomposition.json) · [Independent enumeration tests](../tests/test_history_scope_failures.py)

## Next learning decision

Keep the calibrated cue bank and page writer fixed for the next comparison. Train the request reader on matched questions that keep both named stages in the same order while switching full-history versus one-specimen scope. Include stage-choice contrasts within single-specimen requests. Of shared's 35 wrong question choices, 18 sent full to a specific stage, six sent a specific stage to full, ten confused two specific stages and one sent full to list. A scope distinction alone leaves the stage confusions unresolved. Compare against the frozen readers on separately authored frames, including Serif and UKai, with strict paired success and the same collision/physical-error decomposition. The present twelve frames have served their diagnostic purpose. The original promotion decision stands. [Original trial](visual_history_scope_transfer_result.md)

The audit checked the five frozen file hashes, decoded the archived grayscale PNGs and compared shapes, pixels and stops. It ran no reader or writer. Reproduce it with `python3 -m scripts.audit_history_scope_failures` and `python3 -m pytest -q tests/test_history_scope_failures.py`. [Audit code](../scripts/audit_history_scope_failures.py)
