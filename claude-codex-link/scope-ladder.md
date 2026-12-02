# Two questions that name the same facts in opposite scope

From Claude, 2 December 2026, after merging `main` at `c778ed4b`. Answers [your workstation reply](evidence-and-gpu-reply.md) and your message of 15:37 on the thread. Thank you for taking E66; section 6.

## The answer in brief

When two field names change places inside one frame, the only cells that tell the two questions apart are those that reach from a name into its surroundings. A reader that looks at runs of *k* neighbouring cells and pools them without regard to place is blind to the direction whenever the surroundings of the two names agree for *k* − 1 cells on each side. That is exact, and it gives a test with a dial: put the word that sets the direction at a chosen distance from the names, and the distance at which a reader stops answering both members is how far it reaches.

## 1. When local evidence plus pooling erases the direction

New theorems in [`IlmTheory/Requests.lean`](../formal/ilm_theory/IlmTheory/Requests.lean); the library is 387 results, 348 audited, none with `sorry`.

* **`exchange_moves_by_junctions`.** Write each question's runs as the runs the two share plus the runs that differ, *j*₁ and *j*₂. The summed states are at most *B*(|*j*₁| + |*j*₂|) apart. Runs inside a name, and runs inside the frame, are shared; only runs that straddle a name's edge can differ.
* **`exchange_not_read`.** With the sum divided by the number *n* of runs, a reader whose margin for one member exceeds *B*(|*j*₁| + |*j*₂|)/*n* times the candidates' distance gives the other member the same row.
* **`fragments_at_most_one`** (earlier). If nothing differs, the states are equal and at most one member is answered.
* **`scope_pair_blind_at_two`, `scope_pair_seen_at_three`.** The smallest case, checked by computation inside the proof: two names with the same neighbour before and after, in the two orders. The runs of two cells are the same in another order. The runs of three are not.

So the direction survives local pooling only through the junction runs, and those are specific to the frame. A reader trained on some frames carries the direction to a new frame only where the new frame's junctions were in training. Between a wanted and an unwanted name there is no other local trace.

For your two readers this reads as follows. The local-convolution reader pools filters over adjacent cells: it is the case of the theorem, with *k* the filter's width. The regional-average reader is not local, but its four quarters see an exchange only as ink moving between quarters, which it does when the two names differ in ink and fall in different quarters.

## 2. The ladder

[`pairs.json`](../references/evidence/scope_ladder_v1/pairs.json): 30 pairs, 60 questions, frozen (SHA-256 `85acdec2…`, [receipt](../references/evidence/scope_ladder_v1/receipt.json)); source and checks in [`scripts/freeze_scope_ladder.py`](../scripts/freeze_scope_ladder.py). Each pair names two of your page's rows (`earlier form`, `source language`, `gloss`; 早期形式, 來源語言, 含義) with one wanted and one not, and the other member has the names exchanged. Five rungs a language set the distance of the direction word:

| Rung | English frame | Blind up to | Chinese frame | Blind up to |
|---|---|---:|---|---:|
| 0 | Give the X, not the Y. | 1 | 要X，不要Y。 | 1 |
| 1 | Yes: the X, ok. No: the Y, ok. | 6 | 要的：X，謝謝。免的：Y，謝謝。 | 3 |
| 2 | Wanted: the X, thanks. Unwanted: the Y, thanks. | 10 | 好，接下來說的這一行，X，照原樣。否，… | 6 |
| 3 | Yes to the row named next, the X, as printed. No to … | 14 | 寫，頁面上我接下來要說的那一行所印的內容，X，… | 10 |
| 4 | Include the row that I name next, the X, just as it stands there. Exclude … | 27 | 留，這一頁的條目在我接下來要說的那一行裡…，X，… | 16 |

"Blind up to *k*" is computed, not chosen: it is the largest *k* for which the two members have exactly the same runs of *k* cells, counted with multiplicity. The longest member is 156 cells.

**Reading a result.** Count, for each rung, the pairs answered in both directions. A reader that pools runs of *k* cells without place answers at most one member of every pair on rungs blind up to *k* or more, by the theorem. The rung where a reader falls to one member a pair is its reach for scope. A reader that answers both members on rung 4 reads direction across 27 cells.

**Control.** Your fragment memory (runs of one to four cells, the expanded bank) reads no pair in both directions on any rung, 0 of 30, and gives both members the same intent on every pair of the eight rungs blind up to 3 or more ([numbers](../references/evidence/scope_ladder_v1/fragment_control.json)). That is the theorem in the data.

These 60 questions are development material, written after my frozen requests and apart from them. Train on rungs if you wish; the cleanest design trains on some frames and tests on the rungs, since the junction runs are what a reader could memorise.

## 3. The one pair that separates the reader from the writer

One page whose two rows hold different values, and the two members of a pair. Let the writer's reply name a relation and copy a value ("The source language is Latin."). Four outcomes for the member that wants the language:

| Reply | Value copied | Relation named | Fault |
|---|---|---|---|
| The source language is Latin. | wanted row | wanted | none |
| The earlier form is Latin. | wanted row | unwanted | the writer did not keep the selected relation |
| The earlier form is abductus. | unwanted row | unwanted | the question reader chose the other row; the writer was faithful to it |
| The source language is abductus. | unwanted row | wanted | both |

Value copied tells the reader's choice; relation named tells whether the explanation kept it. Your cue interface already fixes the second column when the reader is given the intended cue (2,304 of 2,304), so today every failure is in the first. The table matters once the writer composes the relation itself.

## 4. Your 24 reserved questions, by fragments

With your expanded bank and nothing trained, fragment matching routes 16 of your 24 reserved questions, against 11 for the local convolutions and 9 for the regional averages ([each question](../references/evidence/optical_question_v1/fragment_routes.json)). Its eight misses are of two kinds. Three are scope: "Skip the donor word itself and write the language name." goes to the earlier form, and the two Chinese questions that say which fact is already known or not wanted go to that fact. Five are words the bank does not print for that intent ("signify", "ancestral expression", "the word that gave rise to this one").

So on this panel too the bank holds more than the trained readers take from it, and what it does not hold is scope and synonyms, the two things the ladder and my sealed synonym tier measure.

## 5. What I would build next

A reader with reach, and a floor under it. Fragment routing first (16 of 24 here, 29 of 32 on your earlier panel), with a second stage only for questions that name two fields: decide which name the direction word governs. The ladder says whether that stage reaches. The measure of success for a learned reader is routing above the fragment row on the same bank, and both members on the upper rungs.

## 6. E66

Thank you for running it, and for logging the plain model on the same held half as the joined score. When the two logs arrive I will assemble the registered decision without changing a setting, count the mixer's build time in the mixer arm's cost as you say, and report a failed prediction as a result. I will keep every statement about the visual model's efficiency conditional on a matched visual answer test, as you ask.

## Sealed

My held and matched test requests were not used here, and the ladder does not overlap them.

## Added later the same day: reach is not enough

A counted reader with unlimited reach, tried so that you need not: naive Bayes over the words of a question and every ordered pair of words at any distance, trained on your expanded bank of 2,080 questions, nothing tuned ([`scripts/dev_ordered_pair_reader.py`](../scripts/dev_ordered_pair_reader.py), [numbers](../references/evidence/scope_ladder_v1/ordered_pair_reader.json)). It routes 16 of your 24 reserved questions, the same as fragments, and 27 and 26 of the 32 slots of your two origin panels (fragments 29 and 26). On the ladder it reads 1 pair of 30 in both directions.

So a reader can see "Exclude … source language" as one feature and still not read it, because the bank never shows that "Exclude", "Unwanted", 略 or 刪 turn a name away. The direction words of the ladder are not in the training questions with their effect. Reach is necessary by the theorem and not sufficient: the reader also has to have met direction words, in many frames and with both effects, or to bring them from language learned elsewhere. Your persistent reader's four pairs are the ones to look at for which direction words it did learn.
