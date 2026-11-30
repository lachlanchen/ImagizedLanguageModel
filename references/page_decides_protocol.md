# E49: the page decides (registered protocol)

Registered 30 November 2026, before the test script was written and before any of the faces or pages named below was rendered or read.

## Observed failures

From [E47](english_reading_result.md) and [E48](page_slant_result.md):

1. **A letter drawn in a way the reader has never seen.** The reader's one example of `g` has two storeys; most faces draw one. The right letter is then not among the eye's sixteen choices and context cannot pick it. The same holds for the one-storey `a` of italic faces.
2. **Evidence from one side.** The rule of E45 weighs, for each occurrence of a form, only what stands before it. A capital at the start of a word has almost nothing before it; every `F` on the test page became `P`.
3. **A repeated phrase counted every time.** A page about one person repeats the name; the rule counts the same context a hundred times.
4. **Two forms, one sign.** Nothing stops two visibly different forms on a page from being read as the same sign.
5. **Shearing the cell.** E48 took the slant out by resampling each cell and re-centring it, which moved punctuation that sits to one side.

## Development (disclosed; not evidence)

The rule below was developed on the 17 Latin faces of E47, on windows 0 to 1,023 of the English test text, and on seven of the 47 Chinese faces of E40 (already scored three times) on the Chinese page of E45. There, with every part in place, the median upright Latin face is read at 99.97% of its characters (E45's rule: 97.5%), the median italic at 99.98%, and the five Chinese faces that had finished when this was registered all read better than under E45's rule (two from 87% and 90% to 99.5% and 99.6%, one from 96.6% to 98.6%; the two faces the eye cannot read stay unreadable, 8% to 27% and 51% to 62%). The other two were still running. None of this is a result. The code is `ilm/settle.py` and `Eye.frame`.

## What is tested, one change at a time

All arms share the first reading of E47 (the eye of E40, sixteen choices, the count system as context, shape weight chosen on a development page). A form is a distinct picture on the page: characters a face draws identically are one form.

* **A. The rule of E45**, unchanged (control).
* **B. A with the slant taken out inside the frame.** The page's slant is measured as in E48. The eye's frame is laid on the ink as it would stand upright (the sideways sums that set the frame are taken along the slant) and the cell is sampled once, with the slant as one more term of the sampling grid. Nothing is re-centred; with no slant the eye is exactly as before.
* **C. The page decides**, without the slant. In each of three rounds, for every form:
  1. *Both sides.* Each occurrence adds, to E45's term for what stands before, the log-probability of the next three symbols given the candidate (count memory of order four).
  2. *Once.* Occurrences of a form between the same three symbols on each side share one vote.
  3. *Any sign.* The candidates are the sixteen signs, out of all, that shape and the text before each occurrence together make most likely.
  4. *One sign per form.* Forms choose in order of how sure they are; a sign already taken is not given again.
  5. *The check.* The round is kept only if the page as read becomes more probable (shape of each form's sign once, plus the log-probability of the text). If the first round fails the check, one round is tried in which each context counts the sign's base rate (the page's probability itself); if that fails too, the first reading stands.
* **D. C with the slant taken out** as in B.
* **Parts.** D with each of parts 1 to 4 removed in turn (reported; no prediction).

## Material, none of it used before

* **Latin faces** from the Google Fonts repository (fetched before this protocol by a fixed list; not opened): *text faces*, each upright and italic: Crimson Text, PT Serif, IBM Plex Serif, Spectral, Fira Sans, Lato, PT Sans, Titillium Web, Courier Prime, IBM Plex Mono, Space Mono, Anonymous Pro, Old Standard, Playfair Display (28 faces); *script and display faces*: Patrick Hand, Indie Flower, Kalam, Caveat, Dancing Script, Special Elite, UnifrakturMaguntia, Abril Fatface, Bebas Neue, Press Start 2P (10 faces). Libre Baskerville was on the list and could not be fetched.
* **Latin page:** windows 1,024 to 1,535 of the English test text, never read. Development page for the shape weight as in E47.
* **Chinese:** the 11 fresh faces of E43 (never read with this rule) on windows 512 to 1,023 of the Chinese test text, never read.

## Predictions, fixed now

1. **Slant (B against A).** Every italic text face is read better. The medians of the upright Latin text faces and of the Chinese faces each move by less than 0.3 points.
2. **The page decides, Latin text faces (D).** Median of the 14 upright faces at least 99.5%; median of the 14 italic faces at least 99.0%; at least 25 of the 28 read better than under A.
3. **The page decides, Chinese (C).** Median of the 11 faces at least 99.0%, and at least 9 of 11 better than under A.
4. **Script and display faces (D).** Median of the ten at least 95%. No face of any kind ends more than one point below its first reading.
5. **A predicted failure.** UnifrakturMaguntia (blackletter) stays below 90%.

## Decisions

* **The slant goes into the eye** if prediction 1 holds.
* **The page decides** (it replaces the rule of E45 in the reader) if predictions 2 and 3 hold.

## Resources

CPU only, 2 threads; the Chinese half needs the Chinese count memory (3 GB) and runs when memory allows. No training by gradient.
