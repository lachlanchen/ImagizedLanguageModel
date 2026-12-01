# E59: a language learned from page images alone (registered protocol)

Registered 1 December 2026, before either face named below was opened and before the test script was written.

## Observed limit

Every learner in this project so far was given the text as a sequence of character numbers. The eye read images, but what was counted were codes that someone had assigned. In [E57](layers_of_signs_result.md) the layers themselves were given: letters as codes, words as the strings between spaces. A learner that learns language visually is given neither.

## The learner

It is given lines of print as images and nothing else: no character code, no alphabet, no example of any letter, no word list.

* **Signs.** Each line is cut into runs of ink. Pieces are grouped by the eye (`ilm.eye`, nothing trained): taken in order, a piece joins the form it is most like if the likeness is 0.97 or more, and otherwise starts a form. The forms are the learner's alphabet; their numbers mean nothing outside it.
* **Touching letters.** A form whose first piece can be cut at some column into two halves, each like (0.95 or more) a narrower form seen at least three times and not itself cut, is those two forms. Forms are examined from the narrowest up.
* **Words.** A gap between runs is a word gap if it is wider than the cut between the two kinds of gap on the page (the mixture of E54, the widest 3% capped); a line end is a word gap. A word is the tuple of signs between two word gaps.
* **Two layers.** The count system (`ilm.reader.Reader.build`: counts of orders one to four, cache, induction, copy memory; weights by EM on the last tenth of the learner's own stream) is built over the signs with their gaps, and again over the words. They are joined word by word as in E57 with the share of the sign route fixed at 0.3.
* **The same learner given the text**, for comparison: the same two systems built over the characters and the space-separated words of the same lines, same share.

## What is measured, and with what

Labels are used only to measure, never by the learner. The renderer knows which characters each run of ink holds.

* **Purity:** the share of training pieces whose form's most common label is their own.
* **Bits per character of the learner's own reading:** the total bits its joined model gives to its own stream of signs and gaps on the test lines, over the number of true characters (spaces and line ends included).
* **With a table:** the same plus the bits needed to recover the true characters from its signs by a table of labels per form and gap, counted on the training lines. This is a valid code for the true text.
* The same quantity for the learner given the text.

## Development (disclosed; not evidence)

On two faces read in earlier tests and the validation text, at 131,072 training characters: Merriweather (serif), 627 forms, 347 of them shown to be two known forms, purity 99.6%; own reading 2.532 bits per character with two layers (2.684 with signs alone) against 2.458 (2.622) for the learner given the text; table 0.165. Public Sans, 145 forms, 46 cut, purity 99.7%; 2.473 (2.636) against 2.458 (2.622); table 0.098. Without cutting touching pieces, at 262,144 characters in Merriweather: 2.635 against 2.359. Shares of 0.1, 0.2 and 0.3 were tried; 0.3 was best for both learners.

## Material

* **Faces**, fetched before this protocol by a fixed list and not opened: Piazzolla (serif) and Wix Madefor Text (sans). Brygada 1918 and Kumbh Sans were fetched with them and are kept unopened.
* **Training lines:** the first 1,048,576 characters of the English training text, wrapped at spaces into lines of at most 64 characters, drawn by the face at 28 pixels with the baseline at a known row.
* **Test lines:** the first 131,072 characters of the English test text, drawn the same way.

## Predictions, fixed now, for each face

1. **The alphabet is found:** purity at least 99%.
2. **Learning from images loses little:** the learner's own reading with two layers is within 0.10 bits per character of the learner given the text.
3. **Counted honestly, with the table:** within 0.30 bits per character.
4. **Two layers help a learner that was given neither:** its joined loss is at least 0.08 bits per character below its signs alone.
5. **A predicted difference:** the serif face, whose letters touch more, loses more than the sans face on prediction 2's measure.

## Decision

* **The language is learned from page images alone** if predictions 1, 2 and 4 hold in both faces.

## What this is not

The lines are drawn clean and level in one face and one size, with the baseline given; finding lines on a page and reading other faces with the learner's own alphabet are E53 to E56's work and are not joined to this learner here. The learner predicts; it is not shown to understand. English only: a script without gaps needs the layer above its characters found by counting (E58).

## Resources

CPU only, one process of 2 threads, under 6 GB. No training by gradient.
