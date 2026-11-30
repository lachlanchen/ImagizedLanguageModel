# E35: how many faces until an unseen face is read? (registered protocol, withdrawn)

> **Withdrawn on 30 November 2026, before any layer was scored.** The first of the three trainings had reached update 1,300 of 4,000; no held-out face was evaluated and no number from this test exists. Reason: the owner asked that font independence be solved by a light input layer and not by training on ever more faces. A person reads a new typeface without being trained on it; the test that replaces this one is [E39](reading_eye_protocol.md), an eye with nothing to train. The protocol, the recorded draw of families and the code are kept so that the test can be run later as a comparison.

Registered 30 November 2026, before any code for this test was written. Counted beforehand: each face's coverage of the inventory. The held-out families and the order in which families are added were drawn by a recorded seed before anything was trained (`references/evidence/e35_font_coverage/families.json`, seed 20261135).

## Observed failure

A layer trained on seven faces (six families) reads an unseen serif face at 94.5% of tokens but an unseen display face at 42.0% and two unseen cursive faces at 35.3% and 20.6% ([E30](font_independent_layer_result.md)). A new face is read when it lies within the layer's margin of a face it was trained on (`covered_face_read_exactly`); seven faces cover little of the space of styles.

## One change

The number of training families. Everything else is E30: the same encoder, loss, augmentation, 4,000 updates of 256 images from scratch, canonical cells and seed. More families therefore means fewer updates per face, at the same computation.

* **Faces:** 47 further open-licence faces (SIL OFL, from the Google Fonts repository) in 38 families, each with 2,300 to 21,000 of the inventory's Chinese characters. Faces of one family are never split between training and test.
* **Held out (never trained on):** E30's four faces (Noto Serif, with Noto Serif HK excluded from training as the same family; ZCOOL QingKe HuangYou; Zhi Mang Xing; Liu Jian Mao Cao) and three families drawn by the seed: Sawarabi Gothic, Hina Mincho, Sawarabi Mincho.
* **Training sets, nested:** 6 families (E30's layer, already trained), 12, 24 and all 41, adding families in the seeded order.

## Endpoints

For each of the four layers and each of the seven held-out faces: the share of the face's characters, and of the test page's tokens shown in that face, read as the right one of the 22,298 signs by the layer alone; and bits per character above the canonical page. For the largest layer, the same with context (as in E30) on the serif and the two cursive faces.

## Predictions, fixed now

1. On the display face and on each cursive face, the share of the face's characters read by the layer alone rises at every step: 6 → 12 → 24 → 41 families.
2. With 41 families the display face is read at 60% of its characters or more (E30: 34.7%) and the two cursive faces at 30% or more on average (E30: 21.8% and 4.7%).
3. The serif face does not move by more than one point of tokens, because its errors are signs that share a form.

## Decision

* **More faces buy unseen styles** if prediction 1 holds on all three faces.
* **Coverage reached for cursive** if, with 41 families and context, both cursive pages are read within E30's bar of 0.50 bits. This is not predicted.
* Each prediction is reported as met or missed. There is no other draw of families and no rerun.

## Scope stated in advance

Most added faces are Japanese designs; where a character has a Japanese printed form that differs from the Chinese one, the face shows the Japanese form under the same code point. No added face is a running or grass script, so the cursive faces may stay uncovered; that is the point of prediction 2 being modest.

## Resources

CPU only, 2 threads, 7 GB; three trainings of about one CPU-hour each, checkpointed, run one after another when E33 has finished.
