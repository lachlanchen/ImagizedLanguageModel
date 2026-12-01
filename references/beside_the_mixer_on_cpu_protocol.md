# E71: a small network trained beside the view mixer, on this machine's CPU (registered protocol)

Registered 1 December 2026, before the arms were run. It is the size of [E66](training_beside_the_mixer_protocol.md) that this machine can afford; E66 stays registered as written, for a graphics card.

## Why

The measurements of 1 December locate what counting cannot do: locally the view mixer is as good as MiniMind, and the network's lead is made 16 to a few hundred tokens back, in passages that have no twin earlier in the text ([first principles, 7f to 7h](first_principles_of_efficient_language_learning.md)). The division of labour that follows is a learner that counts what is local and repeated, beside a network asked only for the rest. The claim to test: a network trained on the loss of the join learns what the learner lacks, so that the join is better than the same network trained alone and joined afterwards, at equal training time.

## Material

* Training text: the first 2²⁴ tokens (16,777,216) of MiniMind's token stream (`data/e65/tokens.raw`), the same tokens for every arm.
* Held-out text: the slice (`data/minimind/test_own.txt`), its first 65,536 tokens, scored as in E61 and E66 (the join's share fitted on the first half of the held-out tokens, the join scored on the second half). None of the networks has seen it. The view mixer reads it after the training tokens, learning as it reads, each token predicted before it is learned from.

## Arms (`scripts/gpu/train_with_memory.py`, on 4 CPU threads, one arm at a time, nothing else running)

* **Network**: MiniMind's architecture at a size a CPU can train: width 256, 4 layers, 4 heads, 2 key-value heads, sequences of 256 tokens, batches of 16, AdamW at 5e-4 with 200 steps of warm-up and cosine decay to a tenth, evaluation every 10 minutes, two hours of training.
* **Plain** (`--mode plain`): the network alone, ordinary next-token loss; scored also joined with the mixer of the next arm (`--also-join`), its share fitted in the same way.
* **Beside the mixer** (`--mode mixer --mixer-bits 22`): the same network, its loss that of the join 0.3 · P<sub>mixer</sub> + 0.7 · P<sub>network</sub>; the mixer as in E66 (E64's settings, tables of 2²² cells a view for this length of text). The mixer's own seconds are logged and counted against this arm.

The beside arm runs first, so that its mixer probabilities exist for the plain arm's second score.

## Predictions

1. **A better partner:** after two hours the beside arm's join is at least 0.02 bits per character below the plain network joined with the same mixer afterwards.
2. **Ahead throughout:** at every evaluation from the second on, the beside arm's join is below the plain network joined with the mixer at the same seconds of training (the mixer's seconds counted against the beside arm).
3. **The division of labour shows:** the beside arm's network, read alone, is worse than the plain network at the end.
4. **The join beats either part:** the beside arm's join at the end is below the mixer alone.

## Decision

If 1 and 2 hold, training a network beside the counting learner makes it the better partner at this size, and E66 (at MiniMind's size, on a graphics card) is the test that decides how far this carries. If 1 fails, at this size the network learns nothing different beside the learner, and a joined model is as well made by training the two apart.

## What is not done

The sizes and schedule above are fixed now and not changed after any number is seen. The networks are far smaller and far less trained than MiniMind; no comparison with MiniMind's quality is made here. CPU-seconds on a shared machine are not those of a graphics card; the two arms run under the same conditions.

## Running

```
mkdir -p data/e71/mixer data/e71/plain
python3 -c "import numpy as np; t=np.memmap('data/e65/tokens.raw',dtype=np.int64,mode='r')[:1<<24]; [np.save(f'data/e71/{a}/train_tokens.npy', np.asarray(t, np.int32)) for a in ('mixer','plain')]"
python3 -W ignore scripts/gpu/train_with_memory.py --mode mixer --mixer-bits 22 --train data/e71/none.txt --heldout data/minimind/test_own.txt --tokenizer data/minimind/MiniMind2-Small \
    --hidden 256 --layers 4 --heads 4 --kv-heads 2 --seq 256 --batch 16 --hours 2 --eval-minutes 10 --threads 4 --out data/e71/mixer
python3 -W ignore scripts/gpu/train_with_memory.py --mode plain --also-join data/e71/mixer/memory_probabilities.npz --train data/e71/none.txt --heldout data/minimind/test_own.txt \
    --tokenizer data/minimind/MiniMind2-Small --hidden 256 --layers 4 --heads 4 --kv-heads 2 --seq 256 --batch 16 --hours 2 --eval-minutes 10 --threads 4 --out data/e71/plain
python3 scripts/e71_assemble.py
```

(The training text is given as cached tokens; `--train` names a file that is not read when the cache exists.) The assembly script, committed after this protocol, reads the two logs and writes `references/evidence/e71_beside_the_mixer_on_cpu/result.json`.
