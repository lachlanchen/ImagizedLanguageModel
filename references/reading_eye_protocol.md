# E39: an eye with nothing to train (registered protocol)

Registered 30 November 2026, before any code for this test was written. No form of any held-out face, hand or historic stage has been looked at through the method below.

## Requirement

The model reads language as images. The form of the writing (typeface, weight, size, a hand, an old script) must not get in its way, and handling it must stay a small part of the model: one light input layer, not a network trained on every face.

## Observed failure of the heavy route

A convolutional layer with half a million weights, trained for 3,268 CPU-seconds on seven faces, reads an unseen serif face at 94.5% of tokens, an unseen display face at 35% of its characters and unseen cursive faces at 22% and 5% ([E30](font_independent_layer_result.md)). More faces would cover more styles, at more cost. A person who knows each character in one form reads a new typeface at sight, without being trained on it. What a person brings is not a memory of typefaces; it is an eye whose description of a shape does not change with the things typefaces change.

## One change

The trained layer is replaced by a fixed transformation with no trained weight. Each sign is known in one form only, the canonical printed cell.

1. **Cumulative-ink frame.** Along each axis, a position is re-expressed as the share of ink lying before it (with a constant background share α so that empty margins keep some width), and the cell is resampled on an even grid in those coordinates. With α = 0 this description is unchanged by every monotone stretching of either axis, which includes position, size, width and uneven proportions (to be proved: `cumulative_coordinate_invariant`). It is the map that sends the ink's distribution along an axis to the uniform one.
2. **Stroke directions.** The gradient of the resampled cell is split by its direction into D planes. A direction does not change with the weight or contrast of the ink.
3. **Local pooling.** Each plane is blurred (width σ) and sampled on an 8×8 grid, which tolerates the small displacements that remain.
4. **Match.** The resulting vector is compared by cosine with the same description of the 22,298 canonical cells; the 16 nearest signs are the candidates, and the reader's context chooses among them exactly as in [E33](one_layer_protocol.md) (two passes, β from the same grid on a development page).

**Design choices, made on development faces only.** α ∈ {0.25, 1, 4, no resampling}, D ∈ {4 orientations, 8 directions}, gradient magnitude raised to p ∈ {1, 0.5}, σ ∈ {1.5, 2.5} pixels. The setting is the one that reads most characters, from canonical prototypes alone, on 2,000 seeded characters of each of E30's six non-canonical *training* faces. It is then frozen. Nothing is fitted to any held-out form.

**Learning a hand or a script without a gradient step.** For forms that cannot be derived from print (a personal hand, an old script), the eye is given examples the way a reader is: for each sign, the mean description of its training images in that kind of writing is stored as one more prototype. Splits are those of E33. Secondary: every training image stored as its own prototype.

## Endpoints

With the pages, splits, seeds and scoring of E33, for the four held-out faces, real handwriting and the six historic stages:
1. share of the form's test images, and of its tokens on the test page, read as the right sign: by raw pixels, by the eye from canonical prototypes alone, by the eye with stored examples (hand and historic), each alone and with context; E30's and E33's trained layers are quoted from their own result files;
2. bits per character above the canonical page's 5.860, with intervals;
3. cost: CPU-seconds to describe all prototypes, number of trained weights (none), bytes stored.

## Decision

* **The eye replaces the trained layer for print** if, on the unseen serif face, the eye alone reads at least 92.5% of the tokens shown in that face and the page read with context is within 0.10 bits.
* **It reads an unseen style the trained layer could not** if it reads more of the display face's characters than the 34.7% of E30.
* **It learns a hand without gradient steps** if the handwritten page, read from one stored mean per sign and context, is within 0.50 bits.
* Historic stages (bar 1.0 bit each, with stored means and context) and cursive faces are reported without a prediction.

## Predictions, fixed now

The first two decisions hold. The third holds. Read from print alone, with no handwritten example, the eye reads at least half of the handwritten test images.

## Scope stated in advance

Nothing here finds the cells on a photograph; pages are grids of cells of one nominal size, as in every test so far. An old script is a different set of forms, not a different typeface: the eye is not expected to read seal script from print, and that number is reported for what it is.

## Resources

CPU only, 2 threads, 6 GB. No training. Scoring is saved form by form.
