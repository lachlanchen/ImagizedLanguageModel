# E37: do the page image and the copy memory add? (registered protocol)

Registered 30 November 2026, after E34 and before any code for this test was written.

## Observed

At 2²³ training characters two changes to the E14 count system (5.860 bits per character) each paid, and neither takes a gradient step:

* the copy memory, which proposes what followed the longest match of the recent text in the training text: 5.761, a gain of 0.099 ([E31](suffix_memory_result.md));
* the page-image tilt, which moves the count memory's probability towards characters that fit the page's subject: 5.743, a gain of 0.117 ([E34](page_image_result.md)).

They use different evidence. If they were independent their gains would add to 0.216.

## One change

Both in one system. The count memory is tilted by the page image exactly as E34 chose (κ = 300, λ = 2; nothing reselected), and the copy memory enters the mixture exactly as in E31 (weights by EM on development text for each pair of page match and corpus-match class). The floor and cache decay are refitted on development text as in E14.

## Endpoints

On the 262,144 test targets, at 2²³ training characters:
1. bits per character of the combined system;
2. paired differences from E14, from the E31 system and from the E34 system (article bootstrap; all three have per-target bits on file);
3. the gain by corpus-match class and by whether the target had already appeared in its window.

## Decision

* **The gains add** if the combined gain over E14 is at least 0.173 bits (80% of 0.216), that is, the system scores at most 5.687.
* **They add in part** if the combined system beats both single systems with intervals below zero but gains less than 0.173.
* **They overlap** if it does not beat both.

## Prediction, fixed now

The gains add: at most 5.687 bits per character.

## Resources

CPU only, 2 threads, 4 GB, 15 minutes. E34's tilted probabilities for development and test text are on disk and are reused; the suffix array is rebuilt.
