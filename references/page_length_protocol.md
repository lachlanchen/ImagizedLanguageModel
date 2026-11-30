# E50: how much page does the reader need? (registered protocol)

Registered 30 November 2026, before the test script was written and before any of the faces or passages named below was rendered or read.

## Questions

[E49](page_decides_result.md) read pages of 32,768 characters. A person gets used to a typeface within a few lines. How much page does the rule need? And E49 left one decision open: its slant prediction failed under the old rule, while under the new rule the slant seemed to matter exactly where the first reading is poorest.

## Observed failures

1. On a page of 960 characters in a connected cursive, read by the tool, the first round proposed signs that have no printed form (the mark for unknown characters among them), and the page ended at 92% with one letter left on a rare sign.
2. E49's arm without the slant left two faces unread (27% and 36%) that the arm with it read at 99.5% and 99.8%.

## Development (disclosed; not evidence)

On the 55 Latin faces of E47 and E49 and four passages of the English test text (windows 0, 300, 700 and 1,100), with the change below: at 256 characters the mean share read over text faces is 99.5% with the slant taken out; without it the italic mean is 89.8%. At 64 characters the median over all faces is 99.1% and the mean 93.8%. Two of 1,091 pages ended more than a point below their first reading.

## What is run

The rule of E49 (`ilm/settle.py`), with two things fixed differently:

* **One change:** a sign with no printed form (the space, the line break, the mark for unknown characters) cannot be the reading of an inked cell.
* **No labelled page.** The weight of shape is fixed at 4, the value E47 and E49 chose most often, so nothing about a face is fitted to labels.

Arms: **C**, without the slant; **D**, with the page's slant taken out inside the eye's frame, measured on the passage itself.

## Material, none of it used before

* **Faces** from the Google Fonts repository (fetched before this protocol by a fixed list; not opened). *Text faces*, each upright and italic: Alegreya, EB Garamond, Lora, Nunito, Work Sans, Source Sans 3, Source Code Pro, Karla, Bitter, Libre Franklin, Vollkorn, Cardo, Neuton, Rubik (28 faces). *Script and display faces:* Pacifico, Great Vibes, Satisfy, Sacramento, Shadows Into Light, Permanent Marker, Gloria Hallelujah, Homemade Apple, Cutive Mono, UnifrakturCook, Pirata One, Lobster, Righteous, VT323 (14 faces). Cousine and Tinos were on the list and could not be fetched.
* **Passages:** eight, starting at windows 4,000, 6,000, 8,000, 10,000, 12,000, 14,000, 16,000 and 18,000 of the English test text (a window is 64 characters), none read before. From each start, pages of 64, 128, 256, 512, 1,024 and 2,048 characters.
* A page is one face on one passage at one length. Share read: of the page's inked characters.

## Predictions, fixed now (arm D unless stated)

1. **Four lines.** Text faces at 256 characters: median share read at least 99%, and at least 90% of the pages read at 98% or more.
2. **One line.** Text faces at 64 characters: median at least 98%, and at least 55% of the pages read at 98% or more.
3. **Script and display faces** at 1,024 characters: median at least 98%, and at least 65% of the pages read at 98% or more.
4. **The slant.** At 256 characters the mean share read over the italic text faces is at least 5 points higher in D than in C, and over the upright text faces the two means differ by less than 0.3 points.
5. **No fall.** In D, fewer than 2% of all pages end more than one point below their first reading.

## Decisions

* **Four lines are enough** if prediction 1 holds.
* **The slant belongs in the page rule** if prediction 4 holds.

## Resources

CPU only, 2 threads, under 2 GB. No training by gradient.
