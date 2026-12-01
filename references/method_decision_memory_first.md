# The method chosen: memory first (decision note, 1 December 2026)

The owner asked for the method, the mathematics and the model to be found first, and the building to follow ("You don't have to use the superposition. You just need to find the most efficient algorithm and model. You first find the method, math and model, then work on it."). This note is that decision, with the evidence it rests on, what it is expected to give, and what would show it wrong.

## The cost of learning a language model

Per character of text, training costs

    (positions per character) x (cost of one position) x (passes of gradient descent).

A transformer of L layers and width d costs about L·d² per position (and n·d for attention over n positions). A method is more efficient only if it lowers one of the three factors and keeps the quality.

## What has been measured here

| Finding | Evidence |
|---|---|
| Memorising by counting costs almost nothing and has a ceiling. | Chinese: 5.86 bits per character in 77 CPU-seconds, where a small transformer was at 6.21 after 65,483 (E14, E11b). On MiniMind's text: 4.51 against MiniMind's 2.34 ([first scores](minimind_baseline_first_scores.md)). |
| More counting does not lift the ceiling. | Classes of words as a third route: 1.7459 to 1.7414. Meaning images for every word: no better than for 4,096. A share that follows the context: 0.0003. (Development, validation text.) |
| A small network on top of the counts adds nothing at CPU scale. | 5.860 to 5.859 for 87 times the computation ([E15](ilm_u_result.md)). |
| A readout solved in one pass over random features fails. | 11.7 bits per token against 7.2 for counting (development, `scripts/dev_superposed_field.py`). |
| Larger units help a network. | Two characters per position: 0.200 bits better at half the positions ([E12c](visual_chunking_result.md)). |
| The layer of signs that carries meaning matters most. | Words over letters: 0.376 bits per character ([E57](layers_of_signs_result.md)); above the Chinese character, 0.021 ([E58](signs_above_the_character_result.md)). |
| Nothing depends on what the signs are called. | A learner given only page images loses 0.02 to 0.03 bits ([E59](pixels_only_learner_result.md)). |

## The decision

A network trained by gradient descent is slow because the descent has to write every fact into weights, a little at a time. Counting writes a fact once. The two are good at different things, and the efficient learner gives each its own work.

1. **Memory, written in one pass, with no gradient.** All of the training text is kept and looked up.
   * Exact matches: the count memory and the copy memory, as built.
   * Similar matches: for the present context, the stored contexts nearest to it, and what followed them. This is the part that is missing today. It needs a space in which contexts with like continuations lie near each other.
2. **A small network, trained briefly, whose job is that space.** It is trained to predict as usual, but it is not asked to hold the corpus; the memory does. Its states are the keys of the memory. Learning what is like what is a far smaller task than learning everything that follows everything.
3. **Larger units.** A position is a word or a patch of several glyphs, read by the eye; a small local part spells the unit out. Fewer positions per character.
4. **A start where counting ends.** The network's output is a correction to the count model's prediction, so at its first step the whole model is already at the count model's quality.

Prediction is the join of the three: exact memory, similar memory, and the network's own guess, with shares fitted on held-out text.

## The mathematics

Proved already (Lean, `formal/ilm_theory`):

* A model of larger units is a model of the smaller ones, measured in the same bits (`Layers.letters_multiply_to_the_word`, `Layers.letter_bits_add_to_word_bits`).
* Routes joined with shares are within the log of the share of the best route on every unit, and the join is again a model of the smallest signs (`Layers.joined_within_letters`, `Layers.joined_letter_by_letter`).
* A correction on a base prediction can only use what the base leaves: its gain is bounded by the divergence of the truth from the base, and the best correction attains it (`gain_le_kl`, `tilt_attains` in `Tilt.lean`).
* Reading k signs per position lowers the number of positions by k (`chunk_steps_lower`).
* Counting does not depend on what the signs are called (`Layers.estimate_does_not_depend_on_names`).

To prove for the similar-match memory:

* Exact matching is the special case of similar matching with a space in which only identical contexts are near.
* If contexts within a distance r of each other have next-sign distributions within ε of each other, the memory's estimate from the neighbours within r is within ε of the truth plus the sampling error of their number: the error falls as the space gets better (smaller ε at the same r) and as the text grows (more neighbours), with no further training.
* The joined model is never worse than the best of its routes by more than the log of that route's share.

## What it is expected to give

At the count model's quality the saving is already measured in the hundreds to thousands. At MiniMind's quality nothing is measured yet. The honest expectation is a saving of a few times to some tens of times in training computation against a MiniMind-style model, from three sources that multiply: fewer positions per character, fewer passes because memory holds the facts, and a start at the count model's level. A thousand times at that level of quality is not something the evidence supports today.

## The tests, in order

1. **Does similar-match memory add to exact-match memory?** With the small transformer already trained here on Chinese (6.21 bits per character) as the space: keys from its states over the training text, nearest neighbours for the test text, joined with the count system (5.86). If the join is not clearly below both, the decision is wrong at its first step.
2. **How little training does the space need?** The same with the network stopped at a tenth and a hundredth of its training.
3. **Against MiniMind on MiniMind's text**, same training text and held-back text, bits per character against computation: MiniMind's architecture trained from scratch, and the memory-first model. This needs a GPU for MiniMind's side at full size; scripts are to run unchanged on one consumer card.

## What would show it wrong

* The similar-match memory adds less than 0.05 bits per character to the count system when the network alone is near the count system's quality.
* The network needs as much training to give a useful space as to predict well by itself.
* At equal computation the join is not better than MiniMind's architecture alone.

## Test 1, first run (development; `scripts/dev_similar_memory.py`)

With the small Chinese transformer trained here (7 passes) as the space, one million training positions as keys, 64 neighbours, on the first 16,384 test positions: count model 4.864 bits per character, network 6.870, the memory of similar contexts alone 12.81; counts joined with the network 4.866, counts joined with the similar memory 4.846, network joined with the similar memory 6.752, all three 4.863. The similar memory helps the network (0.118) and adds 0.018 to the counts. The network is 2 bits behind the counts, so the condition under which the decision could be judged was not met: a space taken from a network this weak says little. A network that is good cannot be trained on this machine; MiniMind's released weights can be run on it. The test is therefore repeated with MiniMind as the network and text from outside its training as the new material.

