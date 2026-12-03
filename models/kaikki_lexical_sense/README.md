# Bilingual lexical sense selector

This checkpoint ranks pictured English definitions for a single pictured Chinese usage example. It uses counts learned from 36,808 attached example–definition pairs. The 36,081 examples with an English translation also train a Chinese-to-translation relation and a translation-to-definition relation. Each relation has a forward and reverse table. A candidate can therefore receive support from directly aligned words and from words connected through translations seen in training. Inference receives the Chinese usage and the offered definitions. [Registered equations and feature rules](../../references/kaikki_lexical_sense_protocol.md) · [Corpus and address audit](../../references/kaikki_chinese_senses_result.md)

```python
from ilm.visual_lm.kaikki_lexical import Baseline

model = Baseline.load("models/kaikki_lexical_sense/baseline.pkl")
scores = model.scores(chinese_example_keys, ordered_english_candidate_keys)
chosen_index = model.choose(chinese_example_keys, ordered_english_candidate_keys)
```

A key is the lowercase SHA-256 of 1,024 native 8-bit ink intensities for a 32-by-32 tile. The all-zero tile separates words. The scorer preserves the order and the visible case and punctuation in its inputs. It needs neither a character map nor the other usage of the headword. The first highest-scoring candidate wins. Scores are symmetric mean log lifts above training marginal frequencies, measured in natural logarithms. They are ranking values rather than probabilities of mutually exclusive senses.

The fit retained 42,743 Chinese features and 37,715 English features. Reading and encoding the training bank took 3.46 s, the five expected-count updates per table took 29.37 s, and saving and verifying the state took 0.80 s. Total measured wall time was 33.66 s on one CPU, with peak RSS of 496 MiB and a 4 GiB address-space limit. The fitted pickle occupies 167,316,586 bytes. Use the trusted, digest-verified Git LFS payload. No development or test cases were opened by the fitting program. Selection and paired success are evaluated in the separately frozen comparison. [Fitting receipt](fit.json) · [Scoring implementation](../../ilm/visual_lm/kaikki_lexical.py)

The training pairs come from English Wiktionary contributors via Kaikki and Wiktextract. Different definitions can overlap, English glosses can recur across splits, and examples can be short collocations. The family split and licensing details follow the data release. [Source attribution and CC BY-SA 4.0 terms](../../references/kaikki_chinese_senses_result.md)
