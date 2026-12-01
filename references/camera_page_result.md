# E56: a page as a camera gives it (result)

**The reader reads a page as this camera gives it: medians of 99.2%, 99.1%, 99.0% and 97.0% of a page's characters at the clean, mild, medium and heavy level, on 50 faces never seen and a passage never read, with nothing told to the reader about the page. The reader of E55 found the lines of 0 of the 150 damaged pages. 7 of 7 registered predictions hold.**

[Protocol](camera_page_protocol.md) · [frozen result](evidence/e56_camera_page/result.json) · code `scripts/e56_camera_page.py`, `ilm.lines.photograph_to_lines` · theory `formal/ilm_theory/IlmTheory/Camera.lean`, `Line.lean` · tool `python3 -m ilm.reader read --lines --photo`

The camera is a program (turn, blur, shade from one corner, grain). No photograph from a real camera is read here.

| Level | median | mean | pages at 95% or more | below 90% | lowest | first reading (median) | floor kept (mean) | control: E55's reader (median; lines found) |
|---|---|---|---|---|---|---|---|---|
| clean | 99.2% | 98.7% | 98% | 0% | 92.4% | 95.0% | 0.40 | 99.1%; 100% |
| mild | 99.1% | 98.8% | 100% | 0% | 95.0% | 94.8% | 0.38 | 0.0%; 0% |
| medium | 99.0% | 98.5% | 96% | 0% | 94.1% | 94.7% | 0.42 | 0.0%; 0% |
| heavy | 97.0% | 87.7% | 64% | 18% | 0.0% | 88.7% | 0.44 | 0.0%; 0% |

Upright and italic faces at the heavy level: medians 97.4% and 95.1%. The lowest heavy pages: Assistant 0.0%, LibreBaskerville 0.0%, Philosopher 0.0%, Sen 0.0%, DMSerifText 77.5%, InterTight-Italic 83.0%. The lowest pages at the other levels: DMMono (clean) 92.4%, LibreBaskerville-Italic (medium) 94.1%, Catamaran (medium) 94.8%, LibreBaskerville-Italic (mild) 95.0%. The largest error of the measured tilt on a damaged page is 0.00°.

## Predictions, as registered

1. **Clean, mild and medium: median at least 98% and 90% of pages at 95% or more, at each:** **holds** (clean 99.2%, 98% of pages, mild 99.1%, 100% of pages, medium 99.0%, 96% of pages).
2. **Heavy: median at least 93%:** **holds**, 97.0%.
3. **A predicted shortfall, at least a tenth of the faces below 90% at the heavy level:** **holds**, 18%.
4. **Tilt within 0.25° on every damaged page:** **holds**, largest error 0.00°.
5. **The floor follows the damage:** **holds**, mean floor 0.40 clean and 0.44 heavy.
6. **Without the addition nothing is read (control finds the lines on fewer than a tenth of the damaged pages):** **holds**, 0 of 150.
7. **Clean pages are not harmed:** **holds**, 99.2% against 99.1% for the reader of E55 on the same pages.

## Decision

* **The reader reads a page as this camera gives it** (prediction 1): **yes**.

## Limits

* The camera is a program. It does not bend the page, look at it from the side, compress the picture or cast a shadow with an edge. One size of print (36 pixels).
* The settings were fixed on eight faces read in earlier tests; what was tried and dropped is listed in the protocol.
* A change to the line finder during development altered the default reader by one or two characters a page; it was found by re-running a registered number of E55 and undone, so that E55 reproduces exactly.
