# Training arithmetic at the counting learner’s prediction loss

On the 339-million-token corpus, the ordinary neural language model first reached the frozen counting learner’s test loss between checkpoints at **16.8 and 22.4 times the learner’s counted training operations**. On the 50-million-token prefix, the corresponding bracket was **113.5 to 151.4 times**. The registered fiftyfold criterion therefore failed on the full corpus and passed on the prefix. The comparison uses the completed counting learner with 2²⁴ table cells and a 25.83-million-parameter neural network. Each pair predicted the same 65,535 held-out next tokens with the same tokenizer. [Registration](learner_over_like_text_protocol.md) · [Finer checkpoint registration](learner_over_like_text_early_curve_protocol.md) · [Measured crossings](evidence/e79_learner_over_like_text/qualified_early_crossings.json)

| Counting model and training set | Count model’s test loss (bits/character) | Neural loss at adjacent checkpoints | Neural training seconds | Network/count training operations |
| --- | ---: | ---: | ---: | ---: |
| Counting learner, 50,000,000 tokens | 4.0500 | 4.2149 → 3.8553 | 45.1–60.1 | 113.5–151.4× |
| Counting learner, 339,389,076 tokens | 3.6566 | 4.0169 → 3.6189 | 45.1–60.2 | 16.8–22.4× |
| Simpler 31-view memory, 50,000,000 tokens | 4.3449 | 4.8556 → 4.2149 | 30.1–45.1 | 2,773–4,165× |

The third row answers a separately registered supplementary question at a higher loss. The simpler memory counted 9,030 operations per training token, the richer learner 331,409 and the neural network 167,562,240. The convention counts operations such as hash steps, table reads and multiply-adds. It excludes the count learner’s initial code construction and several neural operations, including normalization and optimizer updates. On the full corpus the counting learner spent 59,313 CPU seconds updating online. The simpler memory pass took 2,229 seconds on the prefix. The reported ratios concern arithmetic at those loss levels. Wall time, board energy, reading from raw pixels and free-answer accuracy each require their own measurement. [Operation convention](../scripts/operations_per_token.py) · [Simpler memory and neural runs](e66b_setting_a_result.md) · [Counting learner’s time and state](evidence/e79_learner_over_like_text/result_24_only.json)

The original five-minute grid put both crossings before the first trained checkpoint. The prespecified 15-second runs qualified at 300 seconds, with absolute discrepancies of 0.00164 and 0.00146 bits per character against the original network in the prefix and full settings, below the 0.05 tolerance. The brackets use adjacent observed checkpoints from one seed per setting. The network went on to achieve lower losses. [Per-checkpoint probabilities and calibration digests](evidence/e79_learner_over_like_text/qualified_early_crossings.json) · [Recount program](../scripts/score_e79_early_crossings.py)

## What counting added to neural predictions

A single mixture weight fitted on development assigned the counting learner 11.65% probability weight on the prefix and 3.08% on the full corpus. The mixture raised the probability assigned to the actual next token on 15,166 of 65,535 test targets in the prefix setting and on 9,348 in the full setting. Average test loss improved in both, with gains below the registered 0.10 bits per character. Serving the mixture requires both predictors. Removing the document that crossed the development/test boundary, selecting the checkpoint again and refitting the weight preserved the direction of both gains. Later predictions in the retained test interval could still condition on that document. [Full mixtures](evidence/e79_learner_over_like_text/result_24_only.json) · [Boundary sensitivity with both character denominators](evidence/e79_learner_over_like_text/network_mixture_boundary.json)

| Training set | Neural model alone | Mixture | Gain, bits/character (95% block interval) |
| --- | ---: | ---: | ---: |
| 50,000,000 tokens | 2.70383 | 2.65514 | 0.04870 (0.03971–0.05769) |
| 339,389,076 tokens | 2.01002 | 2.00320 | 0.00682 (0.00358–0.01006) |

Increasing exposure from 2²⁴ to 2²⁸ training tokens reduced frozen test loss by 1.296 bits per token (95% interval 1.070–1.522). Development loss fell at every registered doubling over that range. Frozen test loss then rose from 4.7978 at 2²⁸ tokens to 5.0693 at the full pass, missing the prespecified 3.85 target. Allowing updates during the test read reduced loss by 1.051 bits per token, exceeding the 0.05 tolerance for freezing. The comparison of table sizes and the joint memory decision await the 2²⁵-cell arm. [Fixed predictions and complete smaller-arm curve](evidence/e79_learner_over_like_text/result_24_only.json)
