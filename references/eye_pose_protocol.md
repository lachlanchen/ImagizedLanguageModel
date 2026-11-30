# E40: the eye keeps where the mark was (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Observed failure, and a disclosure

On the unseen serif face the eye of [E39](reading_eye_protocol.md) reads 93.7% of the face's characters and only 84.5% of the page's tokens (97.4% with context, 0.16 bits above the canonical page, bar 0.10). The tokens it loses are mostly marks that share a shape with another sign and differ in where they sit in the cell or how large they are: the comma read as a closing quotation mark (3.8% of all tokens by itself), 一 as a dash, s as S, o as 0, 三 as ≡. That is what the cumulative-ink frame was built to ignore. Position and size are not noise for every sign.

**Disclosure.** This list came from looking at the serif page after its E39 endpoint was computed, so the serif face is no longer a blind test of what follows. The confirmatory test below therefore uses faces that no experiment has scored.

## One change

The eye's description gets a second, very small part: the pose that the frame removed.

* **Pose:** six numbers per cell: the positions, as fractions of the cell, at which 5%, 50% and 95% of the ink has been passed along each axis. They say where the ink sits and how large it is.
* **Match:** similarity = cosine of the shape descriptions − κ × squared distance between poses.
* **Second candidate, same selection:** measuring ink by stroke length in place of area, by thinning every stroke to one pixel before the frame, so that heavy and light strokes count the same.
* **Chosen on development faces only:** κ from {0, 1, 2, 4, 8, 16} and thinning on or off, by the share of *tokens* of the development text read correctly from canonical prototypes alone, averaged over E30's six non-canonical training faces. κ = 0 without thinning is the E39 eye, so the choice may be to change nothing. Everything else is E39's frozen design.

## Confirmatory test: 47 faces nothing has been scored on

The 47 further open-licence faces in `references/evidence/e35_font_coverage/families.json` (38 families: print, display, brush and pen styles, most of them Japanese designs). The eye has never seen them; eight were used as training input of a network in the withdrawn E35 and none was ever evaluated. For each face, on the test text:
1. share of the face's characters, and of the tokens shown in that face, read as the right sign: raw pixels, the E39 eye, the new eye (each alone);
2. the new eye with context on the first 512 windows of the test text (32,768 targets; β chosen on the development page, as in E39), and bits per character above the canonical text on those windows.

Secondary, not blind for the serif face: the E39 forms (four held-out faces, real handwriting, six historic stages) scored again with the new eye as E39 scored them.

## Predictions, fixed now

1. Alone, the new eye reads more tokens than the E39 eye on at least 40 of the 47 faces.
2. With context, the median face is read at 97% of its tokens or more.
3. With context, at least 35 of the 47 faces are read within 0.20 bits of the canonical text.

## Decision

* **Keeping the pose is right** if prediction 1 holds.
* **The eye reads typefaces it has never seen** if predictions 2 and 3 hold.
* Each prediction is reported as met or missed; faces are listed individually, the worst included.

## Resources

CPU only, 2 threads, 6 GB. No training. Scoring is saved face by face.
