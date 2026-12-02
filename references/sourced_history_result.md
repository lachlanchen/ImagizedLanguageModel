# Writing an illustrated history of a Chinese character

Asked 「請說明『言』的演變，並依次展示甲骨文、金文和小篆。」, the recurrent visual writer produced a single 38-cell image with the actual oracle specimen J04903, bronze B02975, small seal S01648 and the dictionary note “Meaning talk.” The model stopped on its own. The headword was in the training families. The question wording was new. Each historical image came from the pictured source. The writer learned which images to quote and where to put them in a modern sentence. The source note stayed in English. [Original page, pictured question and answer](../models/sourced_history/examples/yan/)

![Complete raw response on the pictured entry for 言](../models/sourced_history/examples/yan/answer.png)

## What generalized to other entries?

We froze two matched 202,036-parameter writers before evaluating 64 held headword families. Half the entries had three stages and half had fewer. All 130 selected specimen bitmaps differed from every training specimen. Each input was an aligned page of labelled rows in shuffled order. The headword was printed on the page, but the writer consumed only the question, keys and values. A decoder step emits a literal shape, copies a visible row of ink or stops. Supervision used 50 literal shapes and project-authored bilingual captions around the recorded sources. This task tests ordering, attribution and instruction following with the page present. It measures neither retrieval without the source nor independent historical scholarship.

| Pictured request, new wording | Questions per language | Exact English replies | Exact Chinese replies |
|---|---:|---:|---:|
| All stages and the meaning | 128 | 126 | 126 |
| Only the stages in conventional order | 128 | 63 | 62 |
| Only the stages in reverse order | 128 | 60 | 60 |
| Only the oracle form or an absence statement | 64 | 0 | 0 |
| Only the bronze form or an absence statement | 64 | 1 | 0 |
| Only the small seal form or an absence statement | 64 | 0 | 30 |

Two new phrasings per language were used for each multiple-stage request and one for each single stage. On one familiar single-stage phrasing per stage, the same writer scored 191/192 in each language. Allowing access to only one chosen row gave 0/128 full accounts in both languages on the new questions. That restriction structurally prevents reproducing several independent, previously unseen source values. Both models received the same 2,000 updates of 24 examples.

## What changed when a source was edited?

On the 32 three-stage entries, the repeated-access writer gave the exact account on all 64 genuine pages and all 64 single-specimen substitutions in each language. Removing a specimen reduced exact replies to 42/64 in each. All three replies agreed with their respective pages in 42/64 cases, below the preregistered 80% threshold. The first failure on an unaltered entry was 渊. The source supplies only oracle and bronze forms. The Chinese answer quoted the bronze image a second time and labelled it small seal. [Raw failed answer and input](../models/sourced_history/examples/zh-miss/)

The 4,354 saved PNGs reproduce all 56 score groups and 256 original/removal/replacement groups in a second pixel recount. The recount took termination from the original decoder record. Public CLI replay of 言, the first Chinese failure and first English success reproduced each answer PNG byte for byte. Training used 4,252 eligible entries from 4,047 families in the local Chinese origin archive. Of these, 4,196 contained an English meaning note meeting the source rule. No network or pretrained language model is required for inference. The two training loops took 77 and 75 CPU seconds respectively, excluding preparation and evaluation. Their narrow task and fixed caption repertoire preclude an efficiency comparison with a general language model.

[Registered design and acceptance criteria](sourced_history_protocol.md) · [All scores and archive fingerprints](evidence/sourced_history_v1/result.json) · [Pixel audit](evidence/sourced_history_v1/audit.json) · [Checkpoints and inference](../models/sourced_history/)
