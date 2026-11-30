# E51: a hand never seen, read from print (registered protocol)

Registered 30 November 2026, before the test script was written and before the page named below was read.

## Observed failure

Knowing only print, the eye names 15% of real handwritten characters and has the right one among its sixteen choices for 42% ([E39](reading_eye_result.md)). Handwriting has so far been read only from stored examples of other people's handwriting: 88.6% of tokens at first reading and 95.1% after getting used to the page by the rule of E45 ([E46](eye_one_hand_result.md)). A person who reads print can make out an unfamiliar hand from the sense of the page, without having been shown that hand.

## Development (disclosed; not evidence)

On two development pages (sample numbers 40 and 41 of the handwriting set, development text), with the rule of [E49](page_decides_result.md): from stored examples 86.0% and 87.3% at first reading, 92.2% and 93.2% by E45's rule, 97.7% and 98.3% with the page deciding; **from print alone** 31.6% and 35.7% at first reading, 32.3% and 38.7% by E45's rule, 91.8% and 92.3% with the page deciding.

## What is run

The pages of E46: each written in one sample number of the handwriting set (44 to 53), so a character has the same image wherever it occurs; characters the set lacks stand in print and are taken as read (about half of a page, as in E46). Text: windows 1,024 to 1,535 of the Chinese test text, never read. Shape weight 4, as E46 chose.

Two readers, each read by the rule of E45 (three rounds) and by the page deciding (`ilm/settle.py` as in E49, with a sign that has no printed form excluded):

* **From stored examples:** the eye's stored means of other samples (`models/eye_memory_zh`), as in E46.
* **From print alone:** the eye knows only the printed form of each character. No handwritten example of any kind is used.

## Predictions, fixed now

1. **From stored examples, the page deciding:** the median page is read at 97% of its handwritten tokens or more, and all ten pages are read better than by E45's rule.
2. **From print alone, the page deciding:** the median page is read at 88% or more, and every page at 75% or more.
3. **From print alone, E45's rule:** every page stays below 50%. The gain is the rule, not the pages.
4. No page under either reader ends below its first reading.

## Decision

* **The reader reads a hand it has never seen from print alone** if prediction 2 holds.

## Resources

CPU only, 2 threads, 4 GB (the Chinese count memory). No training by gradient.
