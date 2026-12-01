# E67: where a sentence stands, found by the learner and counted on (registered protocol)

Registered 1 December 2026, before the test script was written and before any learner with these marks had read the test texts.

## Observed

In [E64](view_mixer_result.md) MiniMind and the view mixer were compared token by token on a slice of MiniMind's text. The tokens that carry most of the gap are punctuation and function words: the comma (2.67 bits for the mixer, 1.23 for MiniMind), the full stop (3.14 and 1.22), a closing bracket (7.45 and 1.16), a closing quotation mark (6.08 and 1.17). On the first token of a sentence the two are level (after a full stop 6.73 and 6.59). The mixer's views see the last five signs and the passage. They do not see the state of the sentence: how long the clause has run, how it began, what is open.

## The one change

Marks of that state for every position, and views over them (`ilm/structure.py`). Nothing else in the learner changes.

* **Found by the learner** (`find_trackers`, `tracker_marks`). It is told nothing about any script. The mixer's own code by company groups signs that keep the same company; every branch of that tree down to depth 8 that holds between 0.2% and 25% of the training text is a candidate class. For a class A two marks can be kept while reading: how many signs since the last member of A (in buckets), and the sign that followed that member. A class is scored by counting alone, on the first 2²⁰ signs of the training text: the kinds of next sign (the sixteen branches at depth 4) are counted for every (kind of last sign, mark) on the even places, and the bits saved over counting by the kind of last sign alone are measured on the odd places. The six best classes for each mark are kept, skipping a class more than half inside one already kept. Views: for a "since" class its count alone, its count with the last sign, and its count with which member it was; for an "after" class the following sign with the last sign.
* **Given by hand** (`hand_marks`), for comparison: the same kind of marks with the classes named in advance (sentence ends 。！？!? and the line end; pauses ，,、；;：:; opening and closing brackets and quotation marks; quote signs that toggle). Thirteen views: signs since the sentence began and since the last pause; what is open; the first sign of the sentence, of the clause; the last punctuation sign.

## Material and arms

Three learners, each as in E64 except for the marks and for its tables, which have 2²² cells a view (2²⁴ for the larger views), a quarter of E64's, because the machine is shared with [E65](view_mixer_at_scale_protocol.md). Each reads its training text once and then its test text, learning throughout.

| Learner | Training text | Test text |
|---|---|---|
| Characters, Chinese Wikipedia | `train.npy`, 8,388,609 characters | `test.npy`, 262,145 characters |
| Characters, MiniMind's text | `train.txt`, 8,388,606 characters | `test_own.txt`, 262,145 characters |
| MiniMind's tokens, MiniMind's text | the 6,477,372 tokens of `train.txt` | the 184,243 tokens of `test_own.txt` |

Arms for each: without marks; with the marks found by the learner; with the marks given by hand. Bits per character of the test text (unknown characters charged as in E64). For the token learner also the join with MiniMind as in `scripts/e64_token_join.py` (share 0.2). Intervals by resampling blocks of 512 signs.

## Development (disclosed; not evidence)

With small tables (2²⁰ and 2²² cells) and development text. MiniMind's tokens, one million training tokens: 4.894 bits per character without marks, 4.770 with the marks found, 4.745 with the marks given; the learner kept the full stop, the comma, a class of pauses, the line end, and for the "after" mark a class of discourse openers (好的, 此外, 首先, 最后, 另外, 然而, 总之). At 6.5 million tokens and 2²² cells, without and with the marks given: 4.166 and 4.057. Characters, two million training characters: MiniMind's text 4.599, 4.512 and 4.489; Chinese Wikipedia 5.346, 5.230 and 5.206; English 1.699, 1.700 and 1.699. In English the best class found is the space, which the word views already use, and the marks add nothing at the layer of letters; English is therefore not in this test. Tried and of little use: how long a bracket has been open, the number of sentences so far, the last list number, the first two signs of a sentence, marks together with the class of the last sign (each under 0.01). Scoring classes by 64 kinds of next sign in place of 16, with four classes kept, chose nearly the same classes and gave 4.782.

## Predictions, fixed now

1. **Chinese Wikipedia, characters:** with the marks found, at least 0.05 bits per character below the learner without marks, interval below zero.
2. **MiniMind's text, characters:** at least 0.04 below.
3. **MiniMind's text, tokens:** at least 0.05 below.
4. **Finding is nearly as good as being told:** in each of the three the marks found give at least 60% of what the marks given give.
5. **What is found is punctuation:** in each of the three, one of the "since" classes kept holds the text's full stop or its comma.
6. **Closer to the baseline:** joined with MiniMind, the token learner with the marks found reads the slice better than joined without them.
7. **Cost:** finding the classes takes under 10 CPU-minutes for a text, and every pass under 15.

## Decision

* **The state of a sentence can be found by the learner and counted on** if predictions 1 to 4 hold.

## What this is not

Not the baseline's quality: in development the token learner with marks is still more than a bit per character behind MiniMind, and a closing bracket still costs it 5 bits where MiniMind needs 1.3. The marks are kept outside the model and passed to it; a model that keeps them itself while it writes is not built here. The devices are again those of text compression, where contexts of this kind are written by hand; what is tested is that the learner can choose them for itself from its own code.

## Resources

CPU only, one process at a time, under 4 GB.
