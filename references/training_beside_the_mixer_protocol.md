# E66: a network trained beside the view mixer, against the same network trained alone (registered protocol; needs a GPU)

Registered 1 December 2026, before the arm described here was written into the training script. **Not run:** the machine this project is built on has no GPU. It is to be run on one consumer GPU by the owner, or in a later session that has one, exactly as written here. It extends [E61](training_beside_memory_protocol.md), which stays as registered.

## Why

[E64](view_mixer_result.md) located what the cheap learner cannot do. On MiniMind's own text MiniMind leads from the first characters of a passage and its lead grows through the passage; the learner gains half a bit per token from a passage where the network gains more than one. Everything else the learner does at a ten-thousandth of the cost. If a network is trained beside the learner, with its loss computed on the join of the two, a token the learner already predicts asks little of the network, and the network's capacity and training steps go to what is left. The claim to test is that the join then reaches a given quality in less training than the same network alone.

E61 registered this with the count system as the memory. That memory needs four-fold cross-fitting and holds its counts in RAM in proportion to the text (about 32 GB for 50 million tokens). The view mixer needs neither: it predicts every token before learning from it, so one pass in order gives a probability for every training token from a learner that has not seen that token, and its tables are 5 GB whatever the length of the text. It is also the better learner (E64).

## Arms (`scripts/gpu/train_with_memory.py`)

* **Plain** (`--mode plain`): as in E61. MiniMind2-Small's shape (8 layers, width 512, 8 heads, 2 key-value heads, MiniMind's 6,400-token tokenizer), random start, ordinary next-token loss.
* **Beside the mixer** (`--mode mixer`): the same network and optimiser. Its loss is that of the joined prediction 0.3 · P<sub>mixer</sub> + 0.7 · P<sub>network</sub>. The mixer is `ilm.mixer.Mixer` with MiniMind's tokens as its signs and the settings of `scripts/e64_token_join.py` (the last 1 to 5 tokens, skips, eight content tokens alone and with the last token, passage and stretch views, a match from four tokens, 2²⁴ and 2²⁶ cells; the code by company built from the first 6,477,372 training tokens). It reads the training tokens once in order and then the held-out tokens, learning throughout; P<sub>mixer</sub> of a token is what it gave that token before learning from it.
* **Beside the count memory** (`--mode memory`): E61's arm, if the machine has the RAM for it. Optional.
* All arms: AdamW, learning rate 5e-4 with 200 steps of warm-up and cosine decay to a tenth over the budget, batches of 32 sequences of 512 tokens, two hours of training, evaluation every five minutes. The seconds the mixer takes are logged and counted against its arm.

## Material

As in E61: MiniMind's `pretrain_t2t_mini.jsonl`, all `text` fields joined by newlines; the last 2,000,000 characters are held out and the first 65,536 tokens of them are scored. All arms learn from the same first N tokens of the rest. N = 50,000,000 unless the result states otherwise (for the mixer arm alone N may be the whole text; a second pair of runs at that size is welcome and is to be reported separately). Bits per character on the held-out text; the join's share is fitted on the first half of the held-out tokens and the join is scored on the second half. Because the mixer gives every next token a probability that sums to one, the join is a model.

## Predictions, fixed now

1. **Ahead throughout:** at every evaluation from the second on, the mixer arm's join is below the plain network at the same seconds of training.
2. **Sooner to a given quality:** the plain network needs at least twice as long to reach the quality the mixer arm's join has after 15 minutes of training plus the mixer's own seconds.
3. **Still ahead at the end:** after two hours the join is at least 0.05 bits per character below the plain network.
4. **A predicted cost:** the mixer arm's network, read alone, is worse than the plain network at the end.
5. **The mixer is the better partner:** if the count-memory arm is run, the mixer arm's join is below the count-memory arm's join at the end.

## Decisions

* **Training beside the cheap learner is more efficient at equal quality** if predictions 2 and 3 hold.
* If prediction 3 fails while 2 holds, the learner gives a head start and no lasting gain; that is to be said as such.
* If prediction 1 fails after the first half hour, the idea fails at this size.

## What this is not

A comparison with the released MiniMind, which was trained on all of the text including the held-out part. A claim that the saving, if any, is large: E64's valid join of the learner with the finished MiniMind gained 0.057 bits per character at a fiftieth of the text, so a finished network has little left to take from the learner; what is tested here is the path to that quality, where the learner's knowledge is free and the network's is not.

## Smoke test (disclosed; not evidence)

Run on this machine's CPU after the arm was written, at toy size and with small tables (`--mixer-bits 20`): a network of 1.2 million parameters, 684,400 training tokens of the same text. The mixer read all 743,887 training and held-out tokens in 27 seconds and reads the held-out text at 4.72 bits per character (the count memory in E61's smoke test: 5.22). The untrained network reads it at 9.06 and the join at 4.709. Two minutes of training on CPU moved the network from 9.058 to 9.048, so nothing is learned from this run except that the code works end to end.
