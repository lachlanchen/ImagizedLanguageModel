# E18: discovering words from transitional statistics (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Question

A visual reader of Chinese or cuneiform gets no word boundaries; the script does not mark them. Can a count memory find words by itself?

Harris (1955) proposed that boundaries lie where the variety of possible next symbols rises. Saffran, Aslin and Newport (1996) showed that 8-month-old infants segment words from transitional probabilities after two minutes of exposure. The count memory holds exactly those statistics.

The test needs a script with known boundaries, so it uses English with the spaces removed. English print marks its words, which gives a gold standard for free.

## Data

* **Text:** the pinned LAMBADA novels of the PTLM experiments.
* **Stream:** letters only, lower-cased, with every other character removed. A gold boundary lies between two letters exactly when something other than a letter stood between them in the original text.
* **Counts:** the first 2²³ letters of the memory books (M).
* **Development:** the first 2¹⁸ letters of the tilt-training books (T).
* **Test:** the first 2¹⁸ letters of the held books (H), with book identities kept for the bootstrap.

## Learner

There is no gradient step, no lexicon and no boundary label in training.

* **Counts:** n-gram counts of the unspaced letter stream, for contexts of 1 to 6 letters, in both directions.
* **Branching entropy at each gap:**
  * forward, $H_f$: the entropy of the next letter after the preceding $k$ letters;
  * backward, $H_b$: the entropy of the previous letter before the following $k$ letters.

  Each uses the longest context of at most $k$ letters that was seen at least 5 times.
* **Score:** $H_f+H_b$.
* **Two decision rules:**
  * *Threshold:* a boundary where the score exceeds one threshold. The threshold and $k\in\{2,\dots,6\}$ are chosen on the development stream for boundary F1. These two numbers are the only supervision.
  * *Peak* (parameter-free): a boundary where the score is a strict local maximum, with $k=4$.

## Endpoints

On the test stream:
1. Boundary precision, recall and F1 for both rules.
2. Word-token F1 (a word counts when both of its boundaries are found and none lies inside it).
3. Two baselines: a boundary at every gap, and random boundaries at the gold rate.

Intervals come from the book bootstrap.

## Decision

* **Words are discoverable from counts** if the threshold rule's boundary F1 has a lower bound above both baselines' F1, and the parameter-free peak rule is also above both.
* Otherwise, report which rule fails.

There is no other score, no retuning on test and no rerun.
