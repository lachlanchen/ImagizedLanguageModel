# Setting B of the like-text comparison

Joining the ordinary network with frozen memory after training gave the lowest held-out loss, **2.00607 bits per character**. Training the network beside that memory cost 0.09446 bits per character relative to joining afterwards (paired 95% interval 0.08166–0.10726). Both network fits used the whole-file training pool of 339,389,076 tokens. Each method chose its checkpoint on development, and each join chose its memory share there. All three selected the terminal checkpoint. [Registered protocol](training_beside_the_mixer_like_text_protocol.md) · [Terminal receipt and full curves](evidence/e66b_like_text/setting_B.json)

| Condition | Test bits per character | Optimizer steps | Network training seconds | Frozen memory share at evaluation |
| --- | ---: | ---: | ---: | ---: |
| Ordinary network | 2.01002 | 108,908 | 7,200.1 | 0 |
| Ordinary network joined afterwards | 2.00607 | 108,908 | 7,200.1 | 0.01375 |
| Network trained beside memory, scored joined | 2.10053 | 105,735 | 7,200.0 | 0.06910 |
| One-pass frozen memory | 4.09666 | — | — | 1 |

| Registered prediction | Observed advantage, bits per character (paired 95% interval) | Decision |
| --- | ---: | --- |
| 5. Ordinary network improves on frozen memory by at least 0.30 | 2.08664 (2.01765 to 2.15562) | Met |
| 6. Joining afterwards improves on the ordinary network by at least 0.05, with a positive lower bound | 0.00394 (0.00109 to 0.00679) | Below threshold |
| 7. Training beside improves on joining afterwards by at least 0.01, with a positive lower bound | −0.09446 (−0.10726 to −0.08166) | Opposite direction |

The registered efficiency criterion also failed. The beside arm reached 2.34576 bits per character at its 1,800.2-second evaluation. The ordinary join first reached that level at 1,200.1 seconds, earlier than the 2,700 seconds required for the efficiency claim. Charging both joins the 14,617.1-second memory pass gives 16,417.3 and 15,817.2 seconds, respectively. At the ordinary network’s final quality of 2.01002, the ordinary join first crossed at 6,900.9 network seconds. The beside run ended at 7,200.0 seconds without a crossing. These are first observed crossings on the five-minute evaluation grid. The ordinary and beside fits respectively saw 1,784,348,672 and 1,732,362,240 target positions. The serial run took 8 h 27 min 57 s from memory launch through final audit, including five interruptions of the beside fit and its resumptions. [Time-to-quality curves](evidence/e66b_like_text/setting_B.json)

The independent recount used the saved float32 target probabilities for all 25 evaluations per network. It repeated the 60 development-only share updates from 0.5, replayed both frozen and learning-memory curves, and recovered the checkpoint choices, test losses, paired intervals and timing decisions. The first token in each 65,536-token interval supplies context, leaving 65,535 scored predictions. The test conversion multiplies mean bits per predicted token by 65,536/90,855 decoded characters. Intervals use the mean of 128 consecutive block means, including the final 511-token block, plus or minus 1.96 block standard errors. They measure variation across the test text for one training seed. [Split and input hashes](evidence/e79_station/setting_b_data.json) · [Earlier plain-arm verification](evidence/e66b_like_text/setting_B_plain_completed.json)

One document crosses the development/test boundary. Excluding its 802 development and 1,410 test tokens from share fitting, checkpoint selection and scoring gives 2.01486 ordinary, 2.01167 joined afterwards, 2.10586 trained beside and 4.10130 frozen memory under the registered whole-interval conversion. The retained test has 64,126 tokens and 89,651 decoded characters. Using that denominator gives 1.99799, 1.99483, 2.08823 and 4.06696, respectively. Both calculations use the original prediction histories. The public JSON is byte-identical to the terminal assembly recorded by the owner status and final event at 08:07:57 Hong Kong time on 4 December 2026. Its SHA-256 is `739f233270e35ead8b95df323a7843f1ca6efb65efc647c798d5990c8c59c20c`. [Terminal receipt](evidence/e66b_like_text/setting_B.json)
