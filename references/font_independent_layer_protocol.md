# E30: a font-independent layer (registered protocol)

Registered 30 November 2026, before any code for this test was written. Font coverage had been counted; nothing else.

## Requirement

Language understanding must not depend on the form of the writing: a computer font, a hand, or a historic script should reach the same reading. The model therefore needs a layer that turns any form of a sign into one canonical sign, with everything above that layer unaware of the form.

## Observed failure

The end-to-end pixel model has no such layer. Trained on one sans-serif face, it lost 4.83 bits per character when the same text was shown in a serif face (E12a). Nearest-shape matching to the canonical cells recognised only 75.6 % of serif tokens and cost 1.41 bits (E12e).

## One change

A recogniser is trained to bring every rendering of a character close to its canonical printed cell, across several forms at once, and the frozen count system reads the canonical signs it outputs. The architecture and loss are those of the cross-era encoder (E17): four convolutions and a linear map to 128 dimensions, contrastive loss at temperature 0.07.

* **Canonical form:** Noto Sans CJK SC Regular, 32×32 cells (the cells of every earlier test).
* **Training forms (7 faces, open licences):** Noto Sans Regular and Bold; LXGW WenKai (regular script); ZCOOL XiaoWei; ZCOOL KuaiLe; Ma Shan Zheng (brush); Long Cang (handwriting).
* **Held-out forms, never seen in training (4 faces):** Noto Serif CJK Regular (print; the face of E12a); ZCOOL QingKe HuangYou (display); Zhi Mang Xing and Liu Jian Mao Cao (cursive handwriting styles).
* **Augmentation in training:** shift up to 2 pixels, scale 0.85 to 1.1, stroke thickening or thinning by one pixel.
* **Training:** 4,000 updates of 256 images, fixed seed, checkpointed; no selection of checkpoints.
* A character a face does not contain is shown in the canonical face.

## Endpoints

For each held-out face, with raw pixels and the untrained encoder as controls:
1. **Recognition:** share of the face's characters, and share of the test text's tokens, whose rendering is matched to the right one of the 22,298 canonical signs.
2. **Reading:** bits per character of the frozen E14 count system on the test page shown in that face and read through the layer, minus the 5.860 of the canonical page (article bootstrap).
3. For a face that misses its bar, the same with the layer's evidence combined with context as in E19.

## Decision

* **The layer is font-independent for print** if the serif page is read within 0.10 bits of the canonical page.
* **It extends to handwriting styles** if both cursive faces are read within 0.50 bits.
* Each can fail by itself; the display face is reported without a threshold. There is no other set of faces and no rerun.

## Scope stated in advance

Handwriting-style fonts are one hand each, drawn carefully. They are not a sample of real handwriting, which varies from stroke to stroke and writer to writer. Historic forms have their own tests (E17, E27); one layer for print, hands and historic forms together is the test after this one.

## Resources

CPU only, 2 threads, 6 GB, 60 minutes; the trainer saves its state every 250 updates because the machine restarts hourly.
