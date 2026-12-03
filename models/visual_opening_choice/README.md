# Opening-choice visual writer

This English revision model takes one aligned, pictured sentence and writes an answer PNG. It can keep the source as a single group or split it into two clauses. It begins the second clause with an earlier source span or a stored opening learned from WikiSplit revisions. The input supplies all the other word images, apart from the stored full stop.

## Run the released model

From the repository root, use a new output path.

```sh
python -m scripts.write_visual_opening_choice \
  models/visual_opening_choice/examples/wikisplit_257.png /tmp/choice-answer.png
```

Add `--no-bank` to remove literal-opening votes, or `--model PATH` to select a compatible checkpoint. Input uses the project's 32 × 32 grayscale glyph cells, with a blank cell between words. Words can wrap onto subsequent rows. Read a trusted project pickle with scikit-learn 1.7.2. The checkpoint occupies 34,909,315 bytes and has SHA-256 `d04f1d476d16769482422b972d954f8a8b25c840490baaf329299e65006718de`. [Example input](examples/wikisplit_257.png) · [CLI](../../scripts/write_visual_opening_choice.py) · [Version and checksum receipt](../../references/evidence/opening_choice/cli_replay.json)

## Supervision and behavior

The one-core fit consumed 65,536 WikiSplit training pairs in release order. It learned from 31,375 exact first-clause boundaries and 25,478 sufficiently long matching second-clause suffixes. Of the latter openings, 11,787 matched only the bank, 398 only an earlier source span, and 345 both. Another 12,948 matched neither. There were zero observed empty openings. The decoder preserves one source group when the boundary or opening evidence is too weak. The fit took 28.4 seconds and peaked at 1.29 GiB RSS. The pickle contains the boundary and span estimators, an index of training contexts, the full stop and all 256 bank entries. [Training receipt](../../references/evidence/opening_choice/fit.json) · [Estimator specification](../../references/visual_opening_choice_estimator.md)

On the released 256-page test cohort, 22 outputs matched both human reference clauses in native ink. The matched bank-disabled mode gave zero and the learned WikiSplit boundary comparator gave 30. Twenty pages matched under both full-bank choice and boundary, two under choice alone, and ten under boundary alone. The full-bank writer returned one group on 72 pages, compared with 245 in bank-disabled mode. An exact miss can still be a valid rewording. A readable answer can also assign the wrong participant. On the motivating DiscoFuse page the writer changes the second clause to “He left” although the source names the band. [Frozen outputs](../../references/evidence/opening_choice/predictions.json) · [Native PNG archive](../../references/evidence/opening_choice/answers.zip)

On the first 32 released pages, two masked model reviewers agreed that 15 full-bank answers gave two grammatical sentences and preserved the whole meaning, compared with 16 from the boundary writer and two with the bank disabled. The full-bank writer gained three complete answers and lost four relative to the boundary writer. [Language assessment](../../references/visual_opening_choice_result.md)

The normal CLI reproduced all four published answer PNGs byte for byte on the first released WikiSplit page and the motivating band page, in full-bank and bank-disabled modes. Both bank-disabled replies reproduced the corresponding input PNG. General scans, conversational answers and transfer to other languages have separate input and evaluation requirements. [Reproduce the checks](../../scripts/replay_opening_choice_cli.py)

Wikipedia contributors supplied the source text. WikiSplit was compiled by Jan A. Botha, Manaal Faruqui, John Alex, Jason Baldridge and Dipanjan Das. The WikiSplit material, its rendered example, and derived bank assets are distributed under CC BY-SA 4.0. The historical band specimen comes from the Wikipedia portion of DiscoFuse under CC BY-SA 3.0. The project rendered source words into native glyph images and generated revised outputs. [WikiSplit release](https://github.com/google-research-datasets/wiki-split) · [WikiSplit license](https://creativecommons.org/licenses/by-sa/4.0/) · [DiscoFuse release](https://github.com/google-research-datasets/discofuse) · [DiscoFuse license](https://creativecommons.org/licenses/by-sa/3.0/)
