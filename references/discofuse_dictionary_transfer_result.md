# Does training on Wikipedia revisions transfer to word-origin explanations?

The paired writer preserved the dictionary’s naming fact on 17 of 24 entries. The ordinary writer preserved it on 12 and the passage reader on 19. The paired writer retained five facts that the ordinary writer lost and lost none of the ordinary writer’s twelve. All seventeen were already present in reader answers credited on those same pages. Neither trained writer produced a complete, grammatical two-sentence explanation on any of the 48 pictured pages. [Case-level judgments, image hashes and model identities](evidence/discofuse_dictionary_transfer/scoring.json)

Each entry and its pictured question first went through the same frozen passage reader. Its original selected word images went to both terminal writers, each trained on a million paired Wikipedia revision families. The three arms were the selected passage itself, the ordinarily trained writer’s free answer and the paired writer’s free answer. The reviewers’ task was to judge each against the original page and question. A fact could receive credit in an otherwise ungrammatical answer. [Transfer design](discofuse_dictionary_transfer.md) · [Training and original Wikipedia output](discofuse_terminal_writer_result.md)

| Measure | Passage reader | Ordinary writer | Paired writer |
|---|---:|---:|---:|
| Naming fact retained on the first 24 origins | 19/24 | 12/24 | 17/24 |
| Unsupported claim on those origins | 0/24 | 6/24 | 3/24 |
| Naming fact retained on the 16 further natural pages | 16/16 | 10/16 | 10/16 |
| Naming fact retained on the 8 hypothetical pages | 8/8 | 5/8 | 6/8 |
| Both versions of an edited fact preserved | 8/8 | 4/8 | 4/8 |
| Two independently grammatical sentences across all pages | 0/48 | 0/48 | 0/48 |
| Model selected its stopping action | Passage boundary | 0/48 | 0/48 |

On both scope edits the passage reader retained the material qualification. The paired writer retained it on both versions of one edit, the ordinary writer on neither. For the six other claim edits the corresponding counts were six, three and four. All eight paired-writer output images changed when the source changed. Only four families earned semantic credit on both versions. Both learned writers exhausted the 100-decision decoding limit on every page. [Pair-level decisions and separate scope and claim counts](evidence/discofuse_dictionary_transfer/scoring.json)

The paired writer missed all three preregistered thresholds. It produced 0 of the required 12 complete explanations on the first panel, retained 17 of the required 20 naming facts and preserved both versions of 4 of the required 6 edited facts. The passage reader remains the stronger option for returning the supported fact on this panel. It also missed the two-sentence writing requirement. [Thresholds and grading definitions](discofuse_dictionary_transfer_review.md)

One model-based grader with prior experience on related optical-language tasks reviewed the 144 answers in masked order. The grader used optical readings checked against the original glyph cells, inspected ambiguous passages visually, and could see repeated entries and the companion source on edited cases. The completed ballot was frozen before the arm identities were joined. A separate recount reproduced the archived passage-reader score of 22/24 under the earlier review, compared with 19/24 in this review of identical reader pixels. This disagreement limits the precision of small differences. [Historical baseline](visual_boundary_origin_result.md) · [Reproducible scoring and archived recount](../scripts/score_discourse_transfer.py)
