# E17: one sign across eras (registered protocol)

Registered 29 November 2026, after inspecting the dataset's structure and before any code or model for this experiment was written.

## Question

Can a pixel reader link the historical forms of a Chinese character to its modern form, for characters whose historical forms it has never seen? And can a language memory built from modern print then read a page written in an ancient script?

E12e showed that a nearest-shape recogniser with no training does not even survive a change of modern typeface (76 % of serif characters). The recogniser must be learned. The test here is whether what it learns is the *way forms change*, which would carry over to unseen characters, or only the characters it was shown.

## Data

* **EVOBC** (Guan et al. 2024; CC BY-NC-SA 4.0; `HaisuGuan/EVOBC` on Hugging Face, `Data-EN.zip`, sha256 `c241a53b…cb3c72`). It has 229,170 images of 13,714 characters in six eras:

  | Era | Images | Characters |
  |---|---:|---:|
  | Oracle bone | 75,681 | 1,762 |
  | Bronze | 47,314 | 3,452 |
  | Seal | 13,434 | 9,147 |
  | Spring and Autumn | 9,131 | 1,905 |
  | Warring States | 80,042 | 7,222 |
  | Clerical | 3,568 | 2,890 |

* **Licence:** the images are used for research and are not redistributed in this repository.
* **Modern form:** each character's Noto Sans CJK SC cell, as in E4.
* **Preprocessing, identical for every image:**
  * grayscale, with transparency composited on white;
  * polarity set so that ink is bright, decided by the border pixels, and flipped when the cropped block is more than half ink (amendment below);
  * contrast stretched; cropped to the ink's bounding box; padded to a square;
  * resized to 28×28 and centred in a 32×32 cell.

## Split

Characters are split into two halves by `int(sha256("e17/" + character)[:8], 16) % 2`. Every model is trained on the characters of one half, in all eras, and tested only on characters of the other half. No tested character is seen in training in any form, historical or modern.

## Models

* **Raw pixels:** cosine similarity of the 32×32 cells.
* **Untrained encoder:** the encoder below at its random initialisation.
* **Learned encoder,** one shared network for every era and for modern print:
  * four 3×3 convolutions (32, 64, 128 and 128 channels; the last three with stride 2), then a linear map to 128 dimensions, L2-normalised;
  * trained to bring each historical image close to the modern cell of its character and away from the modern cells of the other characters in the batch (a symmetric contrastive loss, temperature 0.07);
  * 3,000 updates of 256 pairs, AdamW at 10⁻³ with a 200-update warm-up, seed 20261129;
  * historical images are shifted by up to 2 pixels at random.

Two encoders are trained, one per half, and each is tested on the other half (cross-fitting).

## Endpoints

1. **Reading an old form (held-out characters).** For each era, every image of a held-out character is matched to the nearest modern cell among the modern cells of all held-out characters of that half. Top-1 and top-10 accuracy for the three models, and the chance rate 1/N.
2. **The same, against all 22,298 characters of Ω** as candidates (a harder, open setting): top-1 and top-10.
3. **Reading a seal-script page.** The Chinese test text of E4 is re-rendered: every character with a seal image is replaced by its (first) seal image, and all other symbols stay in modern print.
   * Each seal cell is recognised by the encoder that never saw that character, as the nearest modern cell among all of Ω.
   * The frozen E14 count system reads the recognised history and is scored on the true next character, as in E12e.
   * Report: recognition accuracy over the test text's seal cells, and bits per character against the modern page (5.860), for the learned encoder and for raw pixels.
4. The same reading test with clerical-script images.

## Decision

* **The way forms change is learnable and transfers:** on held-out characters the learned encoder's top-1 accuracy (endpoint 1) is at least twice the raw-pixel accuracy, for seal and for clerical script.
* **A modern memory can read an ancient page:** the seal page is read within 1 bit per character of the modern page.
* Each can fail independently, and both outcomes are reported with the measured numbers. Oracle bone and bronze accuracies are reported without a threshold.

There is no checkpoint selection, no change of criteria and no rerun.

## Amendment before any training (29 November 2026)

A visual check of the preprocessed cells, made before any model was trained, showed that rubbings with a paper margin were inverted: the border is white, so the black rubbing block was taken as ink and the sign itself came out dark. The polarity rule now has a second step: if more than half of the cropped block is ink, the block is inverted and cropped again. No model had been trained and no result existed when this was changed.
