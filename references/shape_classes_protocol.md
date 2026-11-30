# E23: do shape classes help a learner that only counts? (registered protocol)

Registered 30 November 2026, before any code for this test was written.

## Observed gap

In [E4](zh_pixel_lexicon_result.md) shape paid where identity had no evidence: 20 bits on characters never seen. That was a neural reader. The count system of [E14](counts_cache_induction_result.md) has no access to shape at all, and on characters seen fewer than 10 times it scores 10.9 to 14.8 bits.

## One change

One expert is added to the E14 mixture: a class model in which a character's class is read off its shape.

    p_class(c | h) = P(class(c) | classes of the last three characters) · P(c | class(c))

* **Class:** the Kangxi radical for a Chinese character (214 classes, from Unihan); every other character is its own class.
* **First factor:** modified Kneser–Ney counts of orders one to four over the class stream of the training text, built exactly as the character memory is.
* **Second factor:** (count of c + 0.5) / (count of the class + 0.5 × members of the class), over all members of the class in the 22,298-character inventory, so that an unseen member has mass.
* **Mixture:** the E14 floor and cache decay are kept frozen; the weights (now up to four per match length) are refitted by EM on the development stream.

Nothing else changes. No gradient step is taken.

## Control

The same model with the radicals shuffled among Chinese characters, so that classes keep their sizes but no longer follow shape. A gain that survives shuffling is not a gain from shape.

## Endpoints

On the 262,144 test targets, bits per character:
1. overall, and for targets seen fewer than 10 times in training (never, and 1–9 times);
2. paired differences against the frozen E14 system and against the shuffled control, with the article bootstrap.

## Decision

* **Shape classes pay in a count learner** if the paired difference against E14 has an upper bound below 0 both overall and on targets seen fewer than 10 times, and the model with true radicals beats the shuffled control overall with an upper bound below 0.
* Otherwise report which part fails. There is no other class definition and no rerun.

## Resources

CPU only, one thread, under 10 minutes and 4 GB.
