# Setting A of the like-text comparison

Joining the ordinary network with frozen memory after training gave the lowest test loss, **2.66886 bits per character**, on the held lines from the first 50 million training tokens. Training the same network beside the memory gave 2.77456. The paired advantage of joining afterwards was 0.10571 bits per character, with a 95% interval of 0.09247–0.11895 over 512-token blocks. The registered prediction of a difference below 0.02 failed. Predictions 1, 2 and 4 held. Each condition selected its checkpoint and each join selected its memory share on development. [Protocol](training_beside_the_mixer_like_text_protocol.md) · [Full curves and registered decisions](evidence/e66b_like_text/setting_A.json)

| Condition | Test bits per character | Network seconds at selected checkpoint | Memory share |
| --- | ---: | ---: | ---: |
| One-pass frozen memory | 4.34493 | — | 1 |
| Ordinary network | 2.70383 | 2,100.2 | 0 |
| Ordinary network joined afterwards | 2.66886 | 2,100.2 | 0.08452 |
| Network trained beside memory, scored joined | 2.77456 | 2,100.3 | 0.16394 |

Both networks had 25,829,888 parameters and ran for 7,200 training seconds plus evaluation and checkpoint time on GPU0. The ordinary fit took 108,997 optimizer steps and saw 1,785,806,848 target positions. The beside fit took 106,671 steps and saw 1,747,697,664. Joining afterwards reuses the ordinary fit. Each joined condition costs one additional 2,229.1-second memory pass when run independently. The ordinary join reached the beside arm’s 900-second quality after 600.0 network seconds, or 2,829.1 seconds including memory, against 3,129.3 seconds for training beside. The serial owner took 4 h 39 min 59 s from resource admission to exit. Per-arm peak device memory and energy were unmetered. [Checkpoints, timings, exposures and arithmetic](evidence/e66b_like_text/setting_A/verification.json)

One document crosses the development/test boundary. Removing its last 36 development and first 38 test tokens from share fitting, checkpoint selection and scoring gives 2.70317 ordinary, 2.66821 joined afterwards and 2.77380 trained beside, using the assembler’s whole-interval character conversion. The retained test text has 84,077 decoded characters. Using that literal denominator gives 2.70298, 2.66802 and 2.77361, respectively. Predictions for retained tokens still use their recorded histories. These are token likelihood measurements from one seed. [Split audit](evidence/e66b_like_text/split_a.json) · [Sensitivity](evidence/e66b_like_text/setting_A/verification.json)
