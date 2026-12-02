# A 25.83-million-parameter network beside an online memory on one RTX 4090 D

At two hours the jointly trained network with memory used 1.6983 registered bits per character. The plain network used 3.2026. Giving the same online memory to the plain endpoint after training brought it to **1.7049**. Joint training provided a further **0.0066** bits per character on these endpoints, below the separately fixed 0.02 margin. Both held-network scores and the original joined endpoint reproduced with zero numerical difference in the independent GPU replay. [Original five predictions](training_beside_the_mixer_protocol.md) · [Equal-memory endpoint comparison](e66_frozen_join_protocol.md) · [Endpoint data and 16 contiguous block differences](evidence/e66_frozen_join.json)

| Training | Memory at evaluation | Registered bits per character |
|---|---|---:|
| Plain network | None | 3.2026 |
| Plain network | Same saved online memory | 1.7049 |
| Alongside online memory | None | 3.4548 |
| Alongside online memory | Same saved online memory | 1.6983 |
| One-pass memory alone | Online memory | 1.7544 |

Each network trained from random initialization on the same 50-million-token prefix using MiniMind's tokenizer and 7,200 measured GPU-training seconds. The memory took an additional 2,655.5 seconds to build and score. Mixture shares were fitted on the first 32,767 predicted held tokens. Both arms were scored on the remaining 32,768 targets (95,443 characters). The memory updated between held tokens, predicting each before learning from it. The registered unit uses the full held corpus's mean characters per token. Multiplying each paired value by 1.002190281 gives bits per character on the exact scored interval. Each model has one seed. [Training curves, wall time and hardware](evidence/e66_training_beside_the_mixer/workstation.json) · [Denominator audit](e66_character_denominator_result.md)

Four registered predictions passed. The joined curve was ahead at all 24 post-initialization measurements. At 900.2 training seconds plus preparation (3,555.7 seconds combined) it scored 1.6162. No plain checkpoint reached that score through 7,200 seconds; the plain curve's best recorded value was 2.1176. This establishes the registered twofold lower bound at the observed checkpoints. The first plain crossing is right-censored, so an exact speed ratio is unknown. The final gap exceeded 0.05, and the jointly trained network evaluated alone was worse than the independently trained network. The optional count-memory condition was untested. Both learned curves worsened after earlier checkpoints; the endpoints and thresholds remained fixed. These results are for token prediction with online memory. A claim about more efficient visual language generation needs an equivalent quality test of generated answer images. [Decisions and comparison details](evidence/e66_registered_decision.json)
