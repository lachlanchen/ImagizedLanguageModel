# E34: the page as one image (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Observed failure

Meaning images built from a character's neighbours within two positions were used as classes to widen the count memory's contexts (E26, E28). They paid 0.006 bits and less with more text: a field of near neighbours repeats what a four-character memory already holds. What that memory and the page cache do not hold is what the page is about: a character that has not yet appeared on the page but belongs to its subject.

## One change

The count memory's prediction is tilted by how well each candidate character fits an image of the whole page.

* **Anchors:** the 4,096 most frequent characters of the training text, laid out as a 64×64 grid.
* **Topic image of a character c:** for each anchor h, T_c[h] = log( (n(h,c) + κ·p(c)) / ((n(h) + κ)·p(c)) ), where n(h,c) counts the training targets c that have h among the characters 4 to 64 positions before them in the same 64-character window, n(h) = Σ_c n(h,c), and p(c) is c's share of targets. Counting only. Characters outside the anchors get a zero image.
* **Page image at a target:** the histogram of the anchors among the characters 4 or more positions before it in its window, normalised to sum to one. The nearest three characters are left to the count memory.
* **Fit of a candidate:** s(c) = ⟨page image, T_c⟩, zero when the page image is empty.
* **Tilt:** q(c) = q_KN(c | last three characters) · exp(λ·s(c)) / Z, with Z the sum over all characters (the form of `tilt` in `formal/ilm_theory/IlmTheory/Tilt.lean`).
* The tilted probability takes the place of the count memory's in the E14 system; the floor, the cache decay and the mixture weights are refitted on development text as in E14.
* **Chosen on development text only:** λ from {0.5, 1, 2, 4} and κ from {30, 300}.

Nothing else changes; no gradient step is taken.

## Controls

* **Shuffled images:** the same pipeline with the topic images permuted among characters by a fixed seed. Its gain should be nil.
* **Mixture form (secondary):** the page-image distribution p(c)·exp(λ·s(c))/Z added as one more expert in the EM mixture, without tilting the count memory.

## Endpoints

On the 262,144 test targets, for training texts of 2¹⁹, 2²¹ and 2²³ characters (table and count memory from the same text):
1. bits per character of the E14 system and of the tilted system; the paired difference at 2²³ with an article-bootstrap interval;
2. the same for the shuffled control and the mixture form at 2²³;
3. the gain separately for targets that already appeared earlier in their window and for those that did not;
4. CPU-seconds and bytes of the topic table.

## Decision

* **It pays** if the interval of the paired difference at 2²³ lies below zero.
* **It is worth having** if the gain at 2²³ is at least 0.02 bits.
* **It grows with text** if the gain at 2²³ exceeds the gain at 2²¹, which exceeds the gain at 2¹⁹.
* If the shuffled control gains more than a quarter of the real gain, the result is reported as not attributable to the images.

## Prediction, fixed now

It pays and is worth having. Most of the gain falls on targets that had not yet appeared in their window. No prediction is made about growth.

## Resources

CPU only, 2 threads, 6 GB, 90 minutes. Each size is saved when finished.
