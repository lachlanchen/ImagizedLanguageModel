# E36: the copy memory over twice the text (registered protocol)

Registered 30 November 2026, after E31 and before any code for this test was written.

## Observed lead

In [E31](suffix_memory_result.md) the gain of the copy memory over the count system grew at every doubling of the text (0.099, 0.143, 0.173, 0.203 bits at 2²³ … 2²⁶ characters) and the share of test characters with a match of four or more rose by about six points each time (36%, 42%, 48%, 54%). The test stopped at 2²⁶ characters because the count tables for 2²⁷ do not fit the 9 GB ceiling. The suffix array does: it needs 8 bytes per character.

## One change

The copy memory alone is given twice the text. The count tables stay those of 2²⁶ characters.

* **Counts:** modified Kneser–Ney over the first 2²⁶ characters, with the page cache and page induction, as the E14 system of that size (5.270 bits).
* **Copy memory:** a suffix array of the first 2²⁷ characters of the same stream (the first half is the text the counts saw).
* **Mixture:** as E31: weights by EM on development text for each pair (page match 0–3; corpus match none, 4, 5, 6–7, 8–11, 12–15, 16–23, 24).

No gradient step is taken.

## Prediction, fixed now

On the 262,144 test targets the system scores at most 5.04 bits per character: at least 0.027 below E31's 5.067 and at least 0.23 below the count system. The share of targets with a match of four or more is at least 58%.

## Endpoints

1. Bits per character; the paired differences from the E14 system of 2²⁶ characters and from E31's system of 2²⁶ characters (article bootstrap; E31's per-target bits are on file).
2. Share of targets at each match length.
3. Build CPU-seconds, bytes and peak memory.

## Decision

* **The lead still grows** if the score is at most 5.04 bits.
* **It is flattening** if the score is between 5.04 and 5.067.
* **It has stopped** if the score is not below E31's.
* If the build does not fit 9 GB the test stops and says so.

## Resources

CPU only, 2 threads, 9 GB; started only when that much memory is free. The count features are saved before the suffix array is built, because the machine restarts hourly.
