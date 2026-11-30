# E25 and E26: meaning held as an image, learned by counting (registered protocol)

Registered 30 November 2026, before any code for these tests was written.

## Idea

The project's premise is that language is image at every level, meaning included. The smallest version that can be tested: give every character a **meaning image**, a 32×32 field built by counting alone, and ask two questions of it. Does it agree with what the character's shape says about its meaning? Does it help a learner that only counts?

The theory is in `Associative.lean`: a field built by superposition merges exactly, is independent of the order of the text, and returns what was stored up to a crosstalk bound.

## The meaning image

From the 2²³ training characters of the Chinese text, and nothing else:
* **Anchors:** the 1,024 most frequent characters.
* **Counts:** for a character *c* and an anchor *a*, the number of times *a* stands within two positions of *c*, on either side.
* **Image:** positive pointwise mutual information, max(0, log₂ n(c,a)·N / (n(c)·n(a))), over the 1,024 anchors, laid out on a 32×32 grid. The layout orders anchors by the first two principal components of their own images; it matters for display only.
* Characters seen fewer than 20 times get no image.

No gradient step is taken and no label is used.

## E25: does the meaning part of a shape agree with meaning learned from use?

* **Labels from shape:** the semantic component of each character (ILM-Etym, the consensus of Wiktionary, Make Me a Hanzi and the Shuowen Jiezi). Control labels: the phonetic component of the same characters.
* **Prediction from use:** for each character, the ten other characters with the most similar meaning images (cosine) vote for its label, leave-one-out: *q(s) = (n_s + λu(s))/(10 + λ)*, λ = 1, with *u* the smoothed label distribution over the other characters, as in E20.
* **Measure:** mean log₂ *q/u* in bits per character, with a bootstrap over characters; and the same with the meaning images shuffled among characters.

**Decision.** The shape's meaning part agrees with meaning from use if the information about the semantic component has a lower bound above 0 and above the upper bound for the phonetic component. Otherwise report what was found.

## E26: do classes of similar meaning help a learner that only counts?

* **Classes:** k-means (512 clusters, cosine, 20 iterations, fixed seed) of the meaning images; a character with no image is its own class.
* **One change:** the class expert of [E23](shape_classes_result.md), with these classes in place of radicals, added to the frozen E14 mixture; weights refitted by EM on the development stream.
* **Controls:** the same classes shuffled among the clustered characters; E23's radical classes (−0.003 bits).
* **Endpoints:** test bits per character overall and by training count, paired against E14 and against the shuffled control, article bootstrap.

**Decision.** Meaning classes pay if the paired difference against E14 has an upper bound below 0 and the true classes beat the shuffled ones with an upper bound below 0. They are **worth having** only if the gain is at least 0.02 bits per character; E23 showed that a rule without a size can pass on a gain that does not matter.

**Secondary, no threshold.** The same comparison with memory, images and classes all built from the first 2¹⁸ … 2²³ characters, and the exponent γ of each learning curve. By `multiplier_grows`, a larger exponent is the only way to an advantage that grows with data.

## Resources

CPU only, one thread, under 20 minutes and 5 GB. There is no other anchor count, window, cluster count or rerun.
