# E33: one layer for print, handwriting and historic forms (registered protocol)

Registered 30 November 2026, before any code for this test was written. Counted beforehand: the size and character coverage of each source, nothing else. E30's two cursive faces were still being scored when this was registered; their numbers are not used here.

## Requirement

The same understanding whatever the form of the writing: a computer font, a human hand, or a historic script that no computer font holds.

## Observed in E30

A layer trained on seven printed and brush-style faces reads a serif face it never saw at 94.5% of tokens (raw pixels 75.6%) and the page costs 0.37 bits more than the canonical page, above the 0.10 bar. Half of its wrong tokens come from ten signs that share a form with another sign of the 22,298-sign inventory (7 and ７, o and ο, r and г, 天 and 夭, 高 and 髙). With the reader's own context it reads 99.1% and the page costs 0.07 bits. Shape alone cannot settle a form that two signs share (`canonical_layer_iff_legible`); shape with context can. The layer has never seen a human hand or a historic form.

## One change

The E30 layer is trained on, starting from its final weights, with real handwriting and historic forms added to the seven faces. The reading is always the layer's candidates combined with context.

* **Real handwriting:** the Traditional Chinese Handwriting Dataset (AI.FREE Team, from STUST EECS; CC BY-NC-SA 4.0): 250,712 handwritten images of 4,803 characters. Samples numbered 0–39 are for training, 40–43 for development, 44–60 for the test. Whether a sample number is one writer is not documented.
* **Historic forms:** EVOBC (CC BY-NC-SA 4.0), six stages: oracle bone, bronze, seal, Spring and Autumn, Warring States, clerical. Within each stage and character, pixel-identical cells are merged and the rest are split by a fixed seed: with three or more cells, one for development, a fifth (at least one) for the test, the rest for training; with two cells, one for training and one for the test; a single cell is for training.
* **Print:** the seven training faces of E30. Its four held-out faces stay held out.
* **Training:** 4,000 further updates of 256 images (96 printed, 80 handwritten, 80 historic; characters drawn uniformly within each source, then one of their training images), the loss, augmentation and optimiser of E30, fixed seed, checkpointed, no selection of checkpoints. Architecture unchanged: four convolutions and a linear map to 128 dimensions.
* **Reading with context:** for each cell the layer gives its 16 nearest canonical signs with similarities s. The reader picks, left to right, the candidate with the largest β·s/τ + log p(c | its own earlier reading), where p is the frozen E14 count system (2²³ characters); two passes; β from {0.25, 0.5, 1, 2, 4} on a development page.

## Pages

The 262,144 test targets are shown in each form. A token whose character has test images in the form shows one of them, drawn uniformly with a fixed seed, so the same character appears in different hands on one page; other tokens are shown in canonical print. The development page (the first 128 windows of development text) uses development images in the same way. For a held-out face every character the face contains is shown in it.

## Endpoints

For the four held-out faces, real handwriting, and each of the six historic stages:
1. the share of test tokens shown in the form;
2. recognition: share of the form's test images, and of its tokens on the page, read as the right one of the 22,298 signs, by raw pixels, by the E30 layer before this training, by the new layer alone, and by the new layer with context;
3. reading: bits per character of the frozen E14 system on the page as read, minus the 5.860 of the canonical page (article bootstrap), for the same four readers.

## Decision

Each is decided with the new layer and context:
* **Print is kept** if the serif page is read within 0.10 bits.
* **Real handwriting is read** if the handwritten page is read within 0.50 bits.
* **Historic forms are read** if each of the six stage pages is read within 1.0 bit; the stages that pass are listed either way.
* **One layer reads all three kinds** if all of the above hold.

There is no other split and no rerun.

## Scope stated in advance

* The historic and handwritten images are new instances of characters the layer has seen in that form in other instances. Characters never seen in a form are the harder question of E17, E19 and E27 and are not retested here.
* Pages are grids of cells. Finding the cells on a photograph of a manuscript is not attempted.
* The handwriting is traditional Chinese in a careful hand; it covers about 65% of the test tokens. Cursive historical hands outside EVOBC are not tested.

## Resources

CPU only, 2 threads, 7 GB. Training about one CPU-hour; scoring is saved form by form because the machine restarts hourly.
