# E65: the view mixer over the baseline's whole text, in one pass (registered protocol)

Registered 1 December 2026, before the test script was written and before the model had read anything of MiniMind's pretraining file beyond its first 8.6 million characters and the 262,145 characters of `test_own.txt`.

## Observed

In [E64](view_mixer_protocol.md) the view mixer read a held-back slice of MiniMind's text at 3.775 bits per character (3.808 when each of its 426 characters that the training text never showed is charged the cost of naming it) after one pass over 8.4 million characters, the first 2% of the file. E64's other arms are still running as this is registered. MiniMind was trained on the whole file, that slice included, and reads the slice at 2.335. In development the mixer's loss fell by 0.19 bits per character for each doubling of its training text at 8 million characters (0.25, 0.23, 0.21, 0.19 from half a million up). The comparison at equal text has not been made.

## The one change

The same learner, with E64's settings for Chinese and nothing else changed, reads all of `pretrain_t2t_mini.jsonl` (1,241,043,656 bytes) once, in file order: the `text` fields joined by line ends, line ends of every kind made one sign. Every character is predicted before it is learned from, so its loss at any place is the loss of a learner that has read exactly the text before that place.

Two things are fixed from E64 so that nothing later in the file is used early. The signs and their code (the tree by company) are those built from the first 8,388,606 characters. A character not among them is the sign for an unknown character, and is charged a further log₂ 1,114,112 = 20.09 bits, the cost of naming it among all code points.

## Measures

* **The slice.** `test_own.txt` is a stretch of the stream (it begins at the first whole line after byte 1,100,000,000, about 88% of the way through). Its bits per character when the learner reaches it, having read everything before it. In E64 the same slice was read after the first 2% only.
* **The curve, on that same slice.** When the learner has read 2ᵏ characters, k = 20 to 28, its state is saved, it reads the slice (learning as it reads, as in E64), and its state is restored, so that what it learned from the slice is forgotten and the pass goes on. This gives the loss on one fixed text after 1 to 268 million characters.
* **Joined with MiniMind on the slice.** As in E64: a token's bits under the learner are the bits of its characters; the two probabilities are mixed with one fixed share. The share is chosen among 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 on the 262,144 characters of the stream that precede the slice, scored by MiniMind for this purpose.
* **Cost.** CPU-seconds of the pass, and the largest memory in use.

## Predictions, fixed now

1. **More text keeps paying:** from 2²³ to 2²⁸ characters the loss on the slice falls by at least 0.5 bits per character in all, and by at least 0.05 at every doubling.
2. **The slice:** read at 3.30 bits per character or below, unknown characters charged (E64: 3.808 after 2% of the text).
3. **Still not the baseline:** the learner is at least 0.4 bits per character above MiniMind on the slice.
4. **Joined, better than the baseline on its own text by more than before:** the join is at least 0.20 bits per character below MiniMind alone, and its gain is larger than the gain E64 finds for the same slice (not yet known as this is registered).
5. **Cost:** the pass takes under 6 CPU-hours on one core and under 10 GB.

## Amendment, 1 December 2026, made before the pass was started

While E64 was being completed its join with MiniMind was found not to be a model. Giving a token "the learner's bits for its characters" credits the learner too much: MiniMind's tokens are pieces of bytes, one token can be the beginning of another, and a rare character is several tokens, so over all next tokens such numbers sum to more than one. Done validly on E64's slice, with a learner of the same kind whose signs are MiniMind's tokens (`scripts/e64_token_join.py`, `evidence/e64_view_mixer/token_level_join.json`), the join is 0.057 bits per character below MiniMind alone [0.051, 0.063], where the invalid one said 0.161.

The join of this test is therefore made the valid way, and the third measure above is replaced:

* **A second learner of the same kind, with MiniMind's tokens as its signs** (the code by company over the 6,400 tokens from the first 6,477,372 tokens; content tokens all but the 200 most frequent; a passage ends at the line-end token; all other settings as for characters) reads the token stream of the same text once, in the same order, up to the end of the slice. The stream is each line's tokens, then the tokens of the 262,144 characters before the slice and of the slice as MiniMind is given them. On the slice it is mixed with MiniMind token by token, with one share chosen among 0.1 to 0.6 on the 262,144 characters before the slice.
* **Prediction 4, restated:** this join is at least 0.10 bits per character below MiniMind alone, and its gain is larger than at 2% of the text (0.057). The 0.20 written above was set from the invalid join and is withdrawn.
* The token learner's loss on the slice and the cost of its pass are reported beside the character learner's. Predictions 1, 2, 3 and 5 are unchanged and are about the character learner.

## Decision

* **One-pass local learning keeps improving at the baseline's scale** if predictions 1 and 2 hold.
* **It reaches the baseline's quality** only if prediction 3 fails. That is not expected.

## What this is not

An equal-quality comparison: prediction 3 says in advance that the quality is not reached. Nor a clean held-out test for MiniMind, which was trained on the slice; that favours the baseline. The tables have 2²⁴ and 2²⁶ cells a view as in E64; at fifty times the text they are far too small for every context met, and cells of rare contexts are overwritten. That is part of what is measured.

## Running

`scripts/e65_view_mixer_at_scale.py`, restart-safe: the model's state is saved every 67 million signs (16 million as first written; the disk could not hold two 5 GB states, so one copy is kept and saved less often; changed on 1 December 2026 during the run, after two processes had been stopped by the machine's memory and disk limits; nothing that is measured depends on it) and at each 2ᵏ, and the pass resumes from the last saved state; the bits of every character are kept in `data/e65`. Then the same script without an argument assembles `references/evidence/e65_view_mixer_at_scale/result.json`.

## Resources

CPU only, one process, under 10 GB.
