# E79: the learner over all of MiniMind's training lines, scored frozen on held-out lines at every doubling of the text (registered protocol; runs on the workstation, one CPU thread)

Registered 3 December 2026, before its script was written and before anything was run. Known at registration: E74 and E76 (frozen). Not known: the results of E77 and E78, whose arms were still reading (at 50 to 54 million of their 67 million tokens), and anything from E66b, which had not started.

## Observation

Every figure the project has at the baseline's scale is of one kind: the learner reads MiniMind's file once and is scored on a slice of 262,144 characters as it reaches it, still learning (E65, E70, E74: 2.826 bits per character against 2.335 for the released network). Three things are wrong with that as a comparison.

1. The released network was trained on the slice. The learner was not.
2. It is one slice of one place in the file.
3. A network trained on the same lines for a counted amount of arithmetic has never been scored on the same tokens as the learner. The article states an arithmetic ratio per token (about 1,700 to train, 550 to read) and has no ratio **at equal quality**.

E66b fixes the network's side: a network of MiniMind's shape trained only on the training lines, scored on held-out lines chosen by a hash of their text. Its memory is the small learner of E64. The learner of E74 to E78 has never read that split.

## What is run

One pass of the learner over the training tokens of the like-text split, **setting B** of [E66b's protocol](training_beside_the_mixer_like_text_protocol.md) (`scripts/gpu/prepare_like_text.py --setting B`: every training line in file order; development and test are the first and the next 65,536 tokens of the held-out lines in the order of their hash). Every token is predicted before it is learned from.

**The learner** is fixed by rules registered earlier and by nothing else:

* E74's learner (counted views with compact cells and E68's layout, the passage superposed, the views of how the passage began), with the field read as E76 decided: vectors of 256 numbers a side, learned while reading, read through each sign's gains;
* pairs of signs with vectors of their own (`field_pairs=18`) if and only if prediction 1 of [E77](pair_vectors_protocol.md) holds;
* a vector for each sign at each time scale if and only if prediction 1 of [E78](scale_vectors_protocol.md) holds, and the field cleared at passage ends if and only if its prediction 3 holds as well.

The code of the signs and the field's starting vectors are built from the first 6,477,372 training tokens, as E66b's memory builds its code.

**Two table sizes:** 2^24 cells a view (E74's) and 2^25, each a run of its own.

**Evaluations.** After 2^20, 2^21, …, 2^28 training tokens and at the end of the text (and after 50,000,000 tokens when setting A's folder is given beside, on setting A's development and test tokens, which is where E66b's setting A stands):

1. the learner's state is saved and kept, so that any evaluation can be replayed from it;
2. the development tokens are read standing straight after the training text read so far, **frozen**: no count, weight or vector changes; the read is repeated and must give the same bits, and a digest of every array of the state must be the same before and after, or the run stops;
3. the test tokens are read the same way;
4. the probability the learner gave each development and test token is saved.

At the end of the text only, development and test are also read with learning on (a secondary score; the saved state is the one before it).

**Kept for every evaluation:** tokens read, CPU-seconds of learning so far (evaluations and saving counted apart), peak resident memory including the writing of states, the bytes of the state, its digest, bits per token and per character on development and test.

## Measure

Bits per token on the 65,536 test tokens, and bits per character with the literal count of characters of the interval (as E66b: the first token of the interval is left out). Differences between two evaluations or two table sizes are taken token by token with 95% intervals over blocks of 512 tokens. Arithmetic is counted as in `scripts/operations_per_token.py`, extended to this learner before any comparison is read; the network's arithmetic is the tokens it has trained on times its operations to train on a token.

## Predictions, fixed now

On the test tokens, frozen, at 2^24 cells unless said.

1. **More text keeps paying.** From 2^24 to 2^28 training tokens the loss falls by at least 0.35 bits per token, and no doubling in that range raises the development loss.
2. **The level.** At the end of the text the loss is at most 3.85 bits per token.
3. **Freezing costs little.** At the end of the text the read with learning on is less than 0.05 bits per token below the frozen read: the lines are short, and what the learner needs of a line it has in its views.
4. **Larger tables pay late.** After 2^24 tokens the two table sizes differ by less than 0.02 bits per token; at the end 2^25 cells are at least 0.02 below 2^24, the interval excluding zero.
5. **The memory is as admitted.** At both sizes the peak resident memory stays below the bytes the script admits before it allocates (the arrays of the state, the token stream, the copies a frozen read keeps, and half a gigabyte).

Read when E66b's logs exist (setting B at the end of the text; setting A at 50,000,000 tokens):

6. **At equal quality the network needs at least fifty times the arithmetic.** The plain network of E66b reaches the learner's test loss only after at least fifty times the arithmetic the learner had spent, or not within its registered 7,200 seconds.
7. **The two are complementary on like text.** The plain network at its chosen checkpoint, joined with this learner's frozen probabilities with one share fitted on development, is at least 0.10 bits per character below the network alone on test, the interval excluding zero.

## Decisions

* If 1 and 2 hold, the article's section on the baseline's scale takes this curve (frozen, held-out lines, the same tokens as the network's) as its measure, and the slice goes to the supplement.
* If 6 holds, the article states the measured ratio of arithmetic at equal quality in place of the ratio per token. If 6 fails, the article states where the network overtakes the learner, in arithmetic.
* If 1 holds, a second stage over more text (every corpus on the workstation that the tokenizer can read) is registered with the table size 4 decides. If 1 fails, no longer run is justified before the learner changes.
* If 4 fails, memory is not what the learner lacks at this scale and the second stage keeps 2^24 cells.

## What is not done

No setting is changed after any number of this test is seen. The held-out lines after the test tokens (about 99% of them) are not read by this test; a roster of them is written (`scripts/gpu/held_out_roster.py`) so that they stay untouched for a later confirmation. The released MiniMind is not compared here: it was trained on every line. The join in 7 uses E66b's saved probabilities and trains nothing.

## Running

Written into this file after the script exists; nothing above is changed by it.
