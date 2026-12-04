# Translating pictured Egyptian with witnessed German substitutions

This CPU writer retrieves a parallel training sentence from the Egyptian sign images. It copies the full published German translation unless a separate pair of training examples supplies evidence for a specific substitution. An edit can combine words into a complete translation absent from training. The source images are font-rendered hieroglyphs in edition-supplied reading order, with word boundaries marked by white cells. [Model and controls](../../references/tla_analogical_writer_protocol.md) · [Corpus and native image conventions](../../references/tla_translation_data_protocol.md)

## Held editing coverage

**The writer made zero edits on the 64 development and 64 test sentences.** The saved traces identify two reasons. On 55 development and 53 test sources, the difference from the retrieved Egyptian sentence fell outside the registered class of contiguous substitutions. The remaining 9 and 11 sources had an admissible change but lacked an independent training witness for it. Every learned and shuffled answer was byte-identical to the intact retrieved German translation. With no changed answers, the sample supplies no estimate of how often an edit repairs or damages meaning. [Frozen decisions and images](../../references/evidence/tla_translation/freeze.json) · [Independent output recount](../../references/evidence/tla_translation_assessment/exact.json)

None of the four arms reproduced a complete attached German wording on either split. Mean native chrF2, a measure of character-sequence overlap, was 0.228 on development and 0.248 on test for the intact retrieved answers, versus 0.119 and 0.112 after exchanging the Egyptian inputs. [Wording scores](../../references/evidence/tla_translation_assessment/wording.json)

Two masked readers each credited one complete proposition among 24 independently selected sources per split. The writer, intact retrieval and shuffled replacement received credit on the same source in each panel. Each reader credited zero complete answers after source exchange. Both improvement criteria failed. The readers agreed on whole meaning across all 144 distinct cards. Neither reported Egyptological certification. [Independent assessment](../../references/tla_translation_assessment_result.md) · [Original examples](../../references/evidence/tla_translation_assessment/specimens.zip)

Searching every training template left the same limit. Across 1,627,136 query–template comparisons, 15,467 admitted a change to the Egyptian source. None matched a directed Egyptian substitution in the learned bank, even before checking the independence of its witnesses or the placement of German words. [Exhaustive search and independent inverse lookup](../../references/tla_all_templates_result.md)

## Use the writer

Supply a horizontal 32-pixel-high grayscale PNG containing the Egyptian sign cells. The command saves the German answer, the retrieved translation before editing and a JSON record of the decision. [CPU CLI](../../scripts/write_tla_analogy.py)

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.write_tla_analogy \
    --source models/tla_analogical_writer/fit_replay/source.png --mode edited \
    --output german.png --base-output retrieved.png --trace decision.json
```

Use `--mode retrieval` for the complete intact translation of the same nearest sentence. Use `--mode shuffled` to retain the choice of template and edit location and change the replacement according to its training frequency band and length. When the learned writer falls back to retrieval, the shuffled control copies the same intact answer. Every mode stops at the end of its selected template. This writing mechanism preserves the punctuation and inflection of the material it copies; a replacement can still disagree grammatically or semantically with its new surroundings. [Runtime](../../ilm/visual_lm/tla_analogical_writer.py)

The trace gives the retrieved TRAIN row, cosine score and half-open Egyptian cell intervals, including white separators. For an edit it also gives the old and new German **word** intervals, the pictured replacement, the supporting row pairs and the number of distinct Egyptian contexts they represent. A witness sharing the template's component or either complete Egyptian source surface is excluded. When multiple top-ranked candidates produce different complete images, the writer copies the original. The first training-source replay includes all three images and their traces. [Training exemplar](fit_replay/source.png) · [Decision trace](fit_replay/edited.json)

## Training evidence and limits on editing

The bank contains 12,712 authentic training rows in 87 components, with 9,762 distinct Egyptian source images and 9,220 distinct German answer images. The search compared 303,724 unordered pairs of neighboring examples. Of these, 38,782 supplied an admissible Egyptian and German substitution. Reading them in both directions produced 77,564 witnesses for 19,082 different directed changes to Egyptian ink. The matched control permuted 5,527 of the 5,534 German replacement types; seven had no other type in their length and frequency bin. [Fit receipt](fit.json) · [Trained index](bank.json.gz)

One component contains 12,138 training rows. For a template retrieved from it, only **16 of the 38,782 unordered witness pairs** have both entries outside that component. An edit must also match the actual Egyptian change and a contiguous old span in the German template. The raw witness total therefore overstates the amount of independent evidence available to most training templates. A recount verified every directed alignment and its reverse from the stored native words. [Witness verification](verification.json)

The one-core service took 18.17 seconds including startup and three fresh-process CLI replays. The index build took 7.48 seconds. Peak recorded cgroup memory was 1,085,845,504 bytes and peak swap was zero. An earlier launch stopped at its resource check before reading the training rows. The three inference assets total 5,463,276 bytes. [Runtime and resource records](verification.json) · [Original training-source answer](fit_replay/edited.png)

On the first reserved source in each cohort, six fresh CPU processes reproduced the frozen answer PNG, intact template PNG and full trace for all three modes. The replay authenticated the four emission files and their 26 public bindings before reading the source PNGs. This verifies the deployed interface on two fixed sources. [Independent CLI replay](../../references/evidence/tla_analogical_cli_replay/verification.json) · [Joint source-only release](../../references/evidence/tla_translation/freeze.json)

## Editions and license

The included parallel material comes from *Original Earlier Egyptian sentences* (corpus v18 premium v1.1, 2024) and *Late Egyptian sentences* (corpus v19 premium v1.0, 2025), edited by Tonio Sebastian Richter and Daniel A. Werning for the Berlin-Brandenburg Academy of Sciences and Humanities, and Hans-Werner Fischer-Elfert and Peter Dils for the Saxon Academy of Sciences and Humanities in Leipzig. The source releases and derived sentence data are licensed under CC BY-SA 4.0. The bank retains edition row addresses and stores rasterized signs and German wording. Published blocks and exact source or target matches define the split components; they do not certify separation by ancient document or formula. [Earlier Egyptian edition](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-Earlier_Egyptian_original-v18-premium) · [Late Egyptian edition](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-late_egyptian-v19-premium) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Split amendment](../../references/tla_translation_data_amendment.md)
