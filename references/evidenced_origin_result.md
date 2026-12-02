# Which part of a pictured dictionary answer breaks first?

Four visual writers each trained from scratch on 28,469 English Wiktionary entries for 153,600 presentations. Each writer could read the pictured source again before emitting another shape or copying another value. We varied the target (the full attested sentence or a clause restricted to the pictured evidence) and the question bank (17 or 2,080 wordings). The restricted target retained 22,879 attested openings and transferred an attested construction to 5,590 entries. The writers each have 696,309 parameters. The four measured GPU fits took 16.6 to 19.9 seconds each after preparation. These times exclude data preparation, grading and prior development.

## A change of wording on 160 new entries

Each cell below gives accepted stopped replies for a full origin, earlier spelling, language and recorded meaning, respectively. Each count is out of 160. An English dictionary supplied the answer vocabulary for both question languages. Half the entries included a gloss. Short answers required exact ink. Full answers required an accepted rendering with the two values and any pictured meaning. The grader accepts a neutral “From” and can miss valid paraphrases. It does not require an explicit distinction between borrowing and inheritance.

| Training target and question bank | English questions | Traditional Chinese questions | Correct full sets of page edits, EN / ZH (of 40) |
|---|---|---|---|
| Original prose, narrow | 126 / 0 / 0 / 0 | 0 / 0 / 160 / 0 | 29 / 0 |
| Supported prose, narrow | 120 / 0 / 0 / 0 | 0 / 0 / 0 / 160 | 30 / 0 |
| Original prose, expanded | 47 / 0 / 0 / 100 | 125 / 0 / 160 / 160 | 7 / 25 |
| Supported prose, expanded | 40 / 0 / 40 / 40 | 80 / 0 / 80 / 160 | 0 / 0 |
| Previously released repeated-read writer | 50 / 21 / 0 / 0 | 0 / 0 / 33 / 0 | 0 / 0 |

All five missed the registered joint criterion. When the narrow supported writer saw the same genuine pages with four familiar questions, it returned 159/160 accepted origin accounts and 160/160 for each single field. The supplementary questions were paraphrases of project-written prompts, with repeated strings. The initial independent author also introduced unrelated headwords and yes/no gloss questions. Both panels were frozen before scoring, and their results are available separately. These are repeated-wording tests across entries. They cannot establish usability on arbitrary questions.

An independent recount checked the output pixels and conservative scores on all 15,600 trials. Under an English origin request, the expanded supported writer printed “From Middle English kingles.” for *kingless*. It also printed “Not recorded.” for *Skowronski*, whose entry gave Polish and the earlier spelling. On *vicinin* a short account left out the supplied gloss. Text that stops early or answers a different question is a consequential failure even when every printed glyph is legible.

[Protocol](evidenced_origin_protocol.md) · [Complete counts and output archive fingerprints](evidence/evidenced_origin_v1/score.json) · [Pixel recount and familiar-cue test](evidence/evidenced_origin_v1/audit.json) · [Question qualification](evidence/evidenced_origin_v1/panel_review.md) · [Weights and original examples](../models/evidenced_origin/)
