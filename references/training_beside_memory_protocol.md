# E61: a network trained beside a memory, against the same network trained alone (registered protocol; needs a GPU)

Registered 1 December 2026. **Not run:** the machine this project is built on has no GPU. The script was smoke-tested on CPU at toy size (below). The test is to be run on one consumer GPU by the owner, or in a later session that has one, exactly as written here.

## Why

The owner's baseline is MiniMind, a conventional small GPT that an ordinary person can train. The first-principles note ([first_principles_of_efficient_language_learning.md](first_principles_of_efficient_language_learning.md)) says a network spends most of its training writing facts into weights, which a count memory holds after one pass, and E60 measured that a network and such a memory have different knowledge. If so, a network that is trained beside the memory, and is asked only for what the memory does not already predict, should reach a given quality of the joined model sooner than the same network trained alone reaches it.

## Arms (`scripts/gpu/train_with_memory.py`, instructions in `scripts/gpu/README.md`)

* **Plain:** MiniMind2-Small's shape (8 layers, width 512, 8 heads, 2 key-value heads, MiniMind's 6,400-token tokenizer), random start, ordinary next-token loss.
* **Beside the memory:** the same network and optimiser. Its loss is that of the joined prediction 0.3 · P<sub>memory</sub> + 0.7 · P<sub>network</sub>. The memory is the count system of this project over the same training tokens; every training token is scored by a memory written from the other three quarters of the text, so the memory has never seen the token it scores.
* Both: AdamW, learning rate 5e-4 with 200 steps of warm-up and cosine decay to a tenth over the budget, batches of 32 sequences of 512 tokens, two hours of training, evaluation every five minutes. The seconds the memory takes to write are logged and counted against the memory arm.

## Material

MiniMind's `pretrain_t2t_mini.jsonl`: all `text` fields joined by newlines. The last 2,000,000 characters are held out; the first 65,536 tokens of them are scored. Both arms learn from the same first N tokens of the rest, N as large as the machine's memory allows (to be stated in the result; 50 million suggested). Bits per character on the held-out text; for the memory arm the join's share is fitted on the first half of the held-out tokens and the join is scored on the second half.

## Predictions, fixed now

1. **Ahead throughout:** at every evaluation from the second on, the joined model of the memory arm is below the plain network at the same seconds of training.
2. **Sooner to a given quality:** the plain network needs at least twice as long to reach the quality the memory arm's joined model has after 15 minutes of training plus the memory's writing time.
3. **Still ahead at the end:** after two hours the joined model is at least 0.05 bits per character below the plain network.
4. **A predicted cost:** the memory arm's network, read alone, is worse than the plain network at the end; it was not asked for what the memory knows.

## Decisions

* **Training beside a memory is more efficient at equal quality** if predictions 2 and 3 hold.
* If prediction 3 fails while 2 holds, the memory gives a head start and no lasting gain; that is to be said as such.
* If prediction 1 fails after the first half hour, the idea fails at this size.

## Smoke test (disclosed; not evidence)

On this machine's CPU, a network of 1.2 million parameters, 1.7 million training characters of the same text, six minutes per arm: both arms run end to end. The memory was written and all tokens scored in 16 seconds; it reads the held-out text at 5.22 bits per character; the untrained network at 9.06; joined 5.16. In six minutes on CPU the network barely moves, so nothing is learned from this run except that the code works.

## What this is not

A comparison with the released MiniMind, which was trained on all of the text including the held-out part. A claim about quality at the end of full training. A claim that the saving, if any, is large: the first-principles note expects a few times, not a thousand.
