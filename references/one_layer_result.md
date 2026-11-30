# E33: one layer for print, handwriting and historic forms (result)

**The combined decision fails. Print is kept: the unseen serif page is read at 99.2% of tokens with context and costs 0.045 bits (bar 0.10). Real handwriting is not read within its bar: 86.9% of tokens with context, 0.57 bits above the canonical page (bar 0.50). Of the six historic stages only clerical passes, and it passes because only a fifth of the page is shown in it. A small network trained on with 192,000 handwritten and 160,000 historic images, for 4,710 CPU-seconds on top of E30's 3,268, does not make one layer for all three kinds of writing.**

[Protocol](one_layer_protocol.md) · [frozen result](evidence/e33_one_layer/result.json) · code `scripts/e33_one_layer.py` · weights `models/e33_one_layer/`

## Registered endpoints

Share of the form's test images read as the right one of 22,298 signs; share of the tokens shown in the form on the test page; bits per character above the canonical page's 5.860 (95% article-bootstrap interval for the reading with context). Tokens not shown in a form are shown in canonical print and read as themselves.

| Form (share of test tokens shown in it) | raw pixels | E30 layer, before | new layer alone | new layer with context | bits above canonical, with context | bar |
|---|---|---|---|---|---|---|
| Noto Serif, unseen face (96%) | 74.1% | 94.1% | 95.4% | **99.2%** | **0.045** [0.030, 0.067] | 0.10 ✓ |
| ZCOOL QingKe HuangYou, unseen display face (94%) | 7.9% | 38.7% | 43.6% | 70.4% | 1.66 | none |
| Zhi Mang Xing, unseen cursive face (82%) | 2.1% | 22.8% | 23.6% | 44.6% | 2.78 | none |
| Liu Jian Mao Cao, unseen cursive face (82%) | 0.5% | 4.8% | 7.3% | 21.2% | 3.69 | none |
| **Real handwriting**, new samples (65%) | 2.0% | 33.1% | 59.4% | **86.9%** | **0.571** [0.516, 0.623] | 0.50 ✗ |
| Oracle bone, new instances (35%) | 0.3% | 1.9% | 4.8% | 16.6% | 1.88 | 1.0 ✗ |
| Bronze (47%) | 0.2% | 2.9% | 8.5% | 21.5% | 2.25 | 1.0 ✗ |
| Seal (68%) | 0.0% | 8.1% | 27.8% | 54.0% | 1.78 | 1.0 ✗ |
| Spring and Autumn (35%) | 0.0% | 0.5% | 6.2% | 17.9% | 1.80 | 1.0 ✗ |
| Warring States (56%) | 0.5% | 4.1% | 9.1% | 23.0% | 2.64 | 1.0 ✗ |
| Clerical (20%) | 3.5% | 32.3% | 38.1% | 60.0% | 0.425 [0.366, 0.474] | 1.0 ✓ |

All columns but the last two are shares of the tokens shown in the form. Share of the form's test images read by the new layer alone: handwriting 56.5%, oracle bone 2.5%, bronze 6.7%, seal 26.3%, Spring and Autumn 4.2%, Warring States 7.8%, clerical 33.5%. The right sign is among the layer's 16 candidates for 92% of handwritten images, 64% of seal images and 13% of oracle-bone images.

## Decisions, as registered

* **Print is kept:** yes.
* **Real handwriting is read** (within 0.50 bits with context): **no**, 0.571.
* **Historic forms are read** (each stage within 1.0 bit): **no**; clerical only.
* **One layer reads all three kinds:** **no**.

## Reading

* Context does most of the work wherever the layer puts the right sign among its candidates: handwriting goes from 59% to 87% of tokens, seal from 28% to 54%.
* For the old stages the layer does not put the right sign among its candidates. With 4,000 updates a network of half a million weights has not learned 160,000 images of six scripts; its training loss was still falling.
* The cost is the point. This route needs a network, its training, and training images for every kind of writing. E30 and this test together took 7,978 CPU-seconds of training. The test that follows, [E39](reading_eye_protocol.md), uses a fixed eye with no trained weight and learns a hand or a script by storing the mean description of a sign's examples.

## Limits

* The handwriting is traditional Chinese in a careful hand and covers 65% of the test tokens; whether a sample number is one writer is not documented.
* Historic test images are new instances of characters the layer saw in that stage in other instances; characters never seen in a stage are not tested here.
* One training run, one seed, no selection of checkpoints.
