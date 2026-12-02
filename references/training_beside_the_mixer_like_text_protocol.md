# E66b: a network trained beside the view mixer, scored on text like its training text (registered protocol; needs a GPU)

Registered 2 December 2026, before its code was written and before anything was run. It replaces the test of [E66](training_beside_the_mixer_protocol.md), whose result is [here](training_beside_the_mixer_result.md).

## Observation

E66 held out the end of MiniMind's file and trained on its beginning. The end of the file is English and the beginning Chinese ([measured](evidence/e66_training_beside_the_mixer/heldout_composition.json)). The learner, which goes on learning while it reads, adapted to the held-out language; the networks could not; both networks were best after fifteen minutes and worsened. The workstation's control, which gave the plain network the same memory after training, put the effect of training beside the learner at 0.0066 bits per character at the endpoints. Whether training beside the learner helps on text like the training text was not tested.

## What is changed, and only this

1. **The split.** A line of `pretrain_t2t_mini.jsonl` is held out when the first eight hexadecimal digits of the SHA-256 of its `text` field, read as a number, are divisible by 100. All other lines are training text, in file order. The held-out lines are put in the order of their full SHA-256 (a fixed shuffle); the first 65,536 tokens of them are the **development** tokens and the next 65,536 the **test** tokens.
2. **The memory is scored frozen.** After its one pass over the training tokens the mixer reads the development and test tokens without learning from them. That is the primary score of every quantity that involves the memory. The same with learning on is reported beside it as a secondary score.
3. **The equal-memory arm.** At every evaluation the plain network is also joined with the same frozen memory. This is the arm the workstation introduced.
4. **Development chooses, test reports.** The share of the join is fitted on the development tokens. Each arm's checkpoint is the evaluation with its lowest development score. Test scores are reported at those checkpoints, and the whole curves are kept.

Everything else is E66's: MiniMind2-Small's shape from a random start, the optimiser, batches of 32 sequences of 512 tokens, 7,200 seconds of training an arm, evaluation every five minutes, the mixer with the settings of `scripts/e64_token_join.py`, its share of 0.3 in the training loss of the arm trained beside it, its seconds counted against that arm.

## Two settings

* **A, the first 50 million tokens.** Training text: the first 50,000,000 tokens of the training lines. Held-out lines: only those that stand before the line holding the 50,000,000th training token, so that development and test come from the same stretch of the file.
* **B, the whole file.** Training text: all training lines. Held-out lines: all of them.

A is run first. B is run if the card is free for it.

## Arms

| Arm | Trained | Scored |
|---|---|---|
| Plain | alone | alone |
| Plain, joined afterwards | alone | joined with the frozen memory |
| Beside | on the join with the memory | joined with the frozen memory |
| The memory alone | one pass | frozen |

## Measure

Bits per character on the test tokens, with the literal count of characters of the scored interval. Differences between arms are taken token by token on the test tokens with 95% intervals over blocks of 512 tokens.

## Predictions, fixed now

Setting A.

1. **On like text the network is ahead of the learner.** The plain network at its chosen checkpoint is at least 0.15 bits per character below the frozen memory.
2. **The learner helps at evaluation.** The plain network joined afterwards is at least 0.03 below the plain network alone, the interval excluding zero.
3. **Training beside adds little where the text is the limit.** The join of the arm trained beside and the plain network joined afterwards, each at its chosen checkpoint, differ by less than 0.02.
4. **No head start worth having.** The plain network joined afterwards reaches the quality the arm trained beside has at 900 seconds within 1,800 seconds.

Setting B.

5. The plain network at its chosen checkpoint is at least 0.3 below the frozen memory.
6. The plain network joined afterwards is at least 0.05 below the plain network alone, the interval excluding zero.
7. **Training beside helps where the text is not the limit.** The arm trained beside is at least 0.01 below the plain network joined afterwards, the interval excluding zero. This is what `IlmTheory.Beside` leads one to expect and it may fail.

## Decisions

* **Training beside the learner is more efficient at equal quality** only if prediction 7 holds and, in setting B, the plain network joined afterwards needs at least one and a half times the seconds of the arm trained beside to reach the quality that arm has at 1,800 seconds. A second seed is required before the claim is used.
* If 3 holds and 7 fails: train the network alone and join the learner at evaluation. That is then the project's baseline for a network with a memory, as the workstation's control already suggests.
* If 1 or 5 fails, the one-pass learner is level with or ahead of the network on like text at this budget. That would be the efficiency claim itself and has to be repeated with a second seed and a longer training budget before it is stated.

## What is not done

No setting is changed after any number of this test is seen. The released MiniMind is not compared here: it was trained on every line, the held-out ones included. A week-long run is not part of this test and should wait for it.

## Running

Written after this protocol was committed (`ae2f359e`); nothing above was changed.

```
# 1. the split by the hash rule (setting A; for B: --setting B and another folder)
python3 scripts/gpu/prepare_like_text.py --jsonl pretrain_t2t_mini.jsonl --tokenizer ./tok --setting A --out runs/e66b_A/data

# 2. the memory's one pass, then its frozen and its learning scores of the development and test tokens
python3 scripts/gpu/train_beside_like_text.py --mode memory --data runs/e66b_A/data --tokenizer ./tok

# 3. the two networks, two hours each
python3 scripts/gpu/train_beside_like_text.py --mode plain  --data runs/e66b_A/data --tokenizer ./tok --out runs/e66b_A/plain
python3 scripts/gpu/train_beside_like_text.py --mode beside --data runs/e66b_A/data --tokenizer ./tok --out runs/e66b_A/beside

# 4. the registered reading
python3 scripts/e66b_assemble.py --runs runs/e66b_A --setting A
```

Disclosures.

* The trainer is a new file, `scripts/gpu/train_beside_like_text.py`, and not options of `scripts/gpu/train_with_memory.py` as first intended, because the workstation's full-corpus run binds that file. The network, optimiser, schedule, batches, loss and checkpoints are copied from it unchanged.
* Each line is tokenised by itself with a line end after it. E66 tokenised the joined text; a line end is a piece of its own for this tokenizer.
* "Frozen" means no count, weight or vector of the learner changes; a read is repeated and must give the same bits, or the run stops. The learner's views still see the held-out text it has read so far in that part, as the network sees its window of 512 tokens; the learner's window is the part so far. The development and the test tokens are each read straight after the training text.
* The memory's share in a join is fitted on all development tokens and used unchanged on the test tokens.
* Characters of an interval are the length of its decoded tokens.
* A smoke test ran on CPU on 2 December 2026 at toy size (1,000,000 training tokens of the first lines of the file, 4,096 development and test tokens, a network of width 64 and two layers trained 90 seconds, tables of 2^18 cells). All four steps ran, the frozen read repeated exactly, and the assembler's recomputed scores agreed with the logged ones. Its numbers are not evidence and are not kept.
