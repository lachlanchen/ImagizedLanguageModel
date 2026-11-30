# E39: an eye with nothing to train (result)

**Mixed, and reported as registered. Two of the three decisions fail by their bars; the comparison with the trained network goes the other way. With no trained weight and one printed example per sign, the eye names 93.7% of the characters of an unseen serif face (raw pixels 74.8%; the trained layer 96.6%), but on a page it reads 84.5% of tokens alone and 97.4% with context, 0.16 bits above the canonical page where the bar was 0.10. Given one stored mean per sign and no gradient step, it names 80% of real handwritten characters (the trained network 57%) and 58%, 54%, 49% and 47% of oracle-bone, bronze, seal and Warring States characters (the network 3%, 7%, 26%, 8%); the handwritten page is 0.66 bits above canonical (bar 0.50) and three of six historic stages are within one bit (the network: one). The eye costs 320 CPU-seconds and no training; the network's training cost 7,978.**

[Protocol](reading_eye_protocol.md) · [frozen result](evidence/e39_reading_eye/result.json) · [design chosen on development faces](evidence/e39_reading_eye/design.json) · code `ilm/eye.py`, `scripts/e39_reading_eye.py` · theory `formal/ilm_theory/IlmTheory/Eye.lean`

## The eye

Three fixed steps, no trained weight: cumulative-ink coordinates on both axes; gradient split into eight directions; blur and an 8×8 grid. A cell becomes 512 numbers. Each sign is known by the description of its one canonical printed cell. The setting (background share 0.25, eight directions, square-root magnitude, blur 1.5 pixels) was the best of 32 on 2,000 characters of each of six development faces, where it named 66.2% of characters against 21.5% for raw pixels; it sat at the edge of its grid in two of four choices.

## Registered endpoints

Tokens are those shown in the form on the 262,144-target test page; bits are per character above the canonical page's 5.860 (95% article-bootstrap intervals for the readings that decide). Trained-network figures are from [E30](font_independent_layer_result.md) and [E33](one_layer_result.md) on the same pages.

**From print alone (one canonical example per sign):**

| Unseen form | raw pixels, characters | **eye, characters** | trained network, characters | eye, tokens alone | **eye, tokens with context** | bits above canonical | trained network with context |
|---|---|---|---|---|---|---|---|
| Noto Serif (print) | 74.8% | **93.7%** | 96.3% | 84.5% | **97.4%** | 0.156 [0.141, 0.177] | 99.2%, 0.045 |
| ZCOOL QingKe HuangYou (condensed display) | 2.5% | **41.5%** | 34.7% (E30), 42.0% (E33) | 37.1% | 57.8% | 2.36 | 70.4%, 1.66 |
| Zhi Mang Xing (cursive) | 0.4% | 5.2% | 24.0% | 9.3% | 20.6% | 3.83 | 44.6%, 2.78 |
| Liu Jian Mao Cao (cursive) | 0.3% | 1.5% | 6.4% | 5.9% | 13.5% | 4.22 | 21.2%, 3.69 |
| Real handwriting | 0.8% | 15.0% | | 15.9% | 37.4% | 2.47 | |

The right sign is among the eye's 16 candidates for 99.8% of serif characters, 75.8% of the display face's, 42% of handwritten images.

**With one stored mean per sign per kind of writing (no gradient step), all kinds in one memory:**

| Form | **eye, images alone** | trained network, images alone | eye, tokens with context | trained network, tokens with context | **eye, bits above canonical** | trained network | bar |
|---|---|---|---|---|---|---|---|
| Real handwriting | **80.3%** | 56.5% | 86.1% | 86.9% | 0.658 [0.585, 0.734] | 0.571 | 0.50 ✗ |
| Oracle bone | **58.1%** | 2.5% | 72.9% | 16.6% | **0.653** [0.582, 0.721] | 1.88 | 1.0 ✓ |
| Bronze | **53.6%** | 6.7% | 68.5% | 21.5% | **0.961** [0.854, 1.054] | 2.25 | 1.0 ✓ |
| Seal | **49.4%** | 26.3% | 66.7% | 54.0% | 1.117 [0.989, 1.230] | 1.78 | 1.0 ✗ |
| Spring and Autumn | **29.1%** | 4.2% | 41.5% | 17.9% | 1.328 | 1.80 | 1.0 ✗ |
| Warring States | **46.5%** | 7.8% | 55.0% | 23.0% | 1.675 | 2.64 | 1.0 ✗ |
| Clerical | 30.2% | 33.5% | 60.9% | 60.0% | 0.458 [0.420, 0.489] | 0.425 | 1.0 ✓ |

Cost: 20 CPU-seconds to describe the 22,298 canonical cells and 299 to describe and average 351,504 training images into 27,148 stored means; 51 MB at 16 bits. No weight is trained. Read from print alone, the old scripts are named at under 6% (seal 5.7%, the others about 1%), as stated in advance: an old script is not a typeface.

## Decisions and predictions, as registered

* **The eye replaces the trained layer for print** (at least 92.5% of serif tokens alone, and within 0.10 bits with context): **no**. 84.5% alone; 0.156 bits with context.
* **It reads an unseen style the trained layer could not** (more than 34.7% of the display face's characters): **yes**, 41.5%.
* **It learns a hand without gradient steps** (handwritten page within 0.50 bits from stored means and context): **no**, 0.658.
* Predicted: half of handwritten test images read from print alone. **No**: 15.0%.
* Historic stages within one bit: oracle bone, bronze and clerical; not seal, Spring and Autumn or Warring States.

## Reading

* **Characters are read; marks are not.** On the serif face the eye names 93.7% of characters and loses ten points when tokens are counted, because a few very common marks are read as look-alikes: the comma as a closing quotation mark (3.8% of all tokens), 1 as l, 一 as a dash, s as S. They share a shape and differ in place or size, which the ink frame removes by design. [E40](eye_pose_protocol.md) keeps the place and size beside the shape.
* **Stored means beat a trained network at learning scripts.** On every historic stage but the smallest the eye with one mean per sign names several times more characters than the network trained on the same images, and it reads handwriting characters better by 24 points. The network catches up only where context can do the work (handwriting with context) or where there is almost nothing to learn from (clerical: 2,903 images).
* **Context is used poorly.** The weight of shape against context came out at the top of its grid for nine of the eleven forms. The eye's similarities are cosines that were never turned into probabilities; handwriting gains only 5.5 points from context where the network gains 27. [E41](eye_adaptation_protocol.md) calibrates them.
* **Cursive from print alone is not read**, by the eye (5%, 2%) even less than by the network (24%, 6%). A person who knows only print does not read running script either; it has to be learned from examples, which this test did for real handwriting and did not do for the cursive faces.

## Limits

* One held-out print face, one display face, two cursive faces here; 47 further faces are scored in E40.
* The handwriting is a careful traditional-Chinese hand; whether a sample number is one writer is not documented.
* Pages are grids of cells of one nominal size; nothing finds the cells on a photograph.
* The confusion list was read after the serif endpoint was computed and is descriptive; because of it the serif face is not a blind test for E40.
* Equal similarities are given to the sign listed first in the inventory. This was fixed before any E39 number existed.
