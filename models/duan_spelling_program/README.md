# Writing commentary from a pictured lemma and spelling

This writer takes two grayscale PNGs, a *Shuowen* lemma and a two-glyph spelling from a separate field of the dictionary. It chooses a complete commentary program learned from Duan’s training notes. A program can emit remembered glyphs and insert the two input glyphs at one or more learned positions. The field contains no numbered rhyme division. Any division in the answer comes from the selected training program. [Registered method](../../references/duan_spelling_program_protocol.md) · [Lightweight CPU inference](portable.md)

Run the packaged writer from the repository root. A lemma uses contiguous 32 × 32 cells in the published Traditional Chinese face. A spelling PNG is 64 × 32, or a single white 32 × 32 cell for an unavailable field.

```sh
python3 -m scripts.write_duan_program --lemma lemma.png --field spelling.png --output commentary.png
```

To try a real entry by headword and one-based clause number, run the following command. On the second 言 clause the writer supplied the documented spelling 語軒 and gave 三部 where Duan gives 十四部. These two demonstration clauses were reserved outside the development evaluation. [Original inputs, both answers, exchanged spelling and exact replay](examples/yan/README.md)

```sh
python3 -m scripts.write_shuowen_note --headword 言 --clause 2 --output commentary.png
```

The default `learned` arm uses the pictured lemma, the final glyph of the supplied spelling, and corpus frequencies for program selection. To replace the spelling after selecting the original program, add `--arm slot_swap --exchanged-field donor.png`. The `exchanged` arm uses the donor for both selection and copying. The `lemma_only` and `global` arms omit the field from selection but may still copy it into the output. The `prior` arm invokes the earlier autonomous next-glyph writer. The CLI reports the stopping rule, output length and how the program used the field. The supplied Python pickle should be loaded only from a trusted source. [Native PNG writer](../../scripts/write_duan_program.py) · [Earlier glyph writer](../duan_glyph_writer/README.md)

The 9,710 training links comprise 370,923 target glyph occurrences and 9,186 distinct pictured input lemmata. On 3,284 links, a contiguous match to the pictured spelling supplied a total of 3,320 copy instructions. The resulting 7,822 distinct programs include 1,467 with at least one slot. Executing the program induced from each training link reproduced its training note on all 9,710 links. This checks that program induction preserves the training targets. [Fit receipt](fit.json) · [Instruction catalogue and counts](programs.jsonl.gz)

The checkpoint SHA-256 is `87500f7399e650ef05dbe678e1510c2d0e262c3000d2e4c17156adab91f671e9`. All six outputs on every one of 1,026 development clauses were frozen before the reference join. The learned arm copied the current spelling on 593 clauses, used a literal program on 423 and used the selected program’s most frequent training spelling on 10 clauses with a missing field. Each of the five program arms ended at the last instruction on all clauses. The prior glyph writer selected EOS on 1,003 and reached its cap on 23. Linked image digests address original PNG files in the archive. [Emission ledger](../../references/evidence/duan_spelling_program/emissions.json) · [Original images](../../references/evidence/duan_spelling_program/pixels.zip) · [Authenticated freeze](../../references/evidence/duan_spelling_program/freeze.json)

## Development results

The learned writer matched **42 of 891** attached complete notes. It met the registered criteria for whole-note improvement over the prior writer and corpus program, and improved spelling recovery over exchanged fields. The 42 exact answers all concerned pronunciation. Thirty-nine gave a spelling and numbered rhyme division, and three also included 古音在 before the division. The learned writer exactly matched zero general explanatory notes. [Independent development report](../../references/duan_spelling_program_result.md) · [Per-arm scores and paired comparisons](../../references/evidence/duan_spelling_program/score.json) · [First complete gain and first failure, with original PNGs](examples/README.md)

| Arm | Whole note / 891 | Unique spelling / 265 | Unique division / 292 | Both / 245 |
|---|---:|---:|---:|---:|
| Learned, original field | 42 | 209 | 154 | 110 |
| Exchanged field | 0 | 0 | 105 | 0 |
| Original program, exchanged payload | 0 | 1 | 154 | 1 |
| Lemma-only program choice | 34 | 206 | 110 | 78 |
| Global program choice | 9 | 218 | 42 | 29 |
| Prior autonomous glyph writer | 0 | 7 | 55 | 5 |

Across all 1,026 clauses the learned writer reproduced a complete training note 520 times. The remaining 506 outputs were absent as complete training sequences. The bank excludes exact note overlap across splits, so any exact development completion is necessarily in the latter category. Exchanging just the copied payload changed 603 answers and zero parsed rhyme divisions. Conditioning selection on the second spelling tile gained 45 correct divisions and lost one against lemma-only selection. [Score breakdown](../../references/evidence/duan_spelling_program/score.json)

In a separate masked reading of 24 sampled clauses, one model reviewer judged four learned answers wholly supported, compared with zero under either field exchange, two under lemma-only program selection, zero under global selection and one for the prior glyph writer. All four were pronunciation comments, and two covered only part of Duan’s note. The learned writer made another unsupported assertion on 20 cards. The reviewer knew the corpus, had prepared the spelling fields and had reviewed the earlier writer. Eight sampled clauses lacked a retained note and one lacked a spelling field. [Joined judgments](../../references/evidence/duan_program_assessment/reading.json) · [Original masked ballot](../../references/evidence/duan_program_assessment/blind/ballot.json)

The model learns formulae from a particular transcription of historical Chinese and a single modern font. A newly combined pictured sequence can place an authentic spelling into an inappropriate note or assign an incorrect rhyme group. [Pictured spelling release](../../references/evidence/duan_copy_fields/preparation.json) · [Corpus provenance and licences](../../datasets/ilm_etym/README.md)

The independent replay compared all 5,130 program choices against the full catalogue distribution and reconstructed all five program arms from the archived instructions and field pixels. Eighteen fresh CLI calls on the first cases in source order for each observed copying mode and exchange change (three clauses in total) returned byte-identical PNGs and the recorded stopping status. The fit and training-target reconstruction took 1.73 seconds including input preparation. Checkpoint restore, source preparation and development generation took 37.30 seconds on one CPU core. Peak resident memory was 817,972 KiB. [Replay and case selection](../../references/evidence/duan_spelling_program/replay.json) · [Independent verification code](../../scripts/replay_duan_program.py)
