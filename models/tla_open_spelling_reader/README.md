# Reading an unfamiliar Egyptian spelling from native sign images

Give the reader a word-spaced Egyptian PNG to obtain an edition lemma ID, transliteration, part of speech and grammatical gloss at each nonempty word. On a spelling it knows, the reader returns the original contextual reader’s complete word record. On a new spelling, it considers all 12,896 analyses attested in FIT. It scores the pictured signs, their order and up to two nearby pictured words on either side. The attached dictionary record describes the predicted lemma and may include several senses or an explicit missing status. [Estimator and controls](../../references/tla_open_spelling_protocol.md) · [Original contextual reader](../tla_contextual_reader/README.md)

## Run the reader

From the repository root, use Python with Pillow, NumPy and RapidFuzz. The input is a 32-pixel-high grayscale PNG of native square sign cells. White cells separate words and count toward the reported physical offsets. The following example uses a constructed six-sign strip formed by repeating the first FIT word. It exercises the unseen-spelling route and has no edition gold label. [Input PNG](fit_probe.png)

```sh
python -m scripts.read_tla_open_spelling \
  --source models/tla_open_spelling_reader/fit_probe.png \
  --mode ordered --output reading.json
```

`words[i].predicted` contains the four marginal winners. `joint_map` is the highest-probability attested tuple; its fields can differ from the marginal winners. For a new spelling, `candidates` and each list in `marginals` show the top eight with probabilities normalized over the full inventory. `confidence` reports the winning probability for each field and for the joint tuple. A candidate’s address identifies a genuine training occurrence. The evidence records give the matched sign runs or neighboring words, their FIT counts and their first training addresses. A nearest-spelling result also reports edit distance, tie count and an original witness. A reported probability describes the estimator’s distribution; its interpretation as a success probability depends on calibration. [Native CLI](../../scripts/read_tla_open_spelling.py) · [Runtime](../../ilm/tla_open_spelling.py)

The Python interface is `OpenReader.load(directory).predict(png_bytes, mode)`. Use `predict_all(png_bytes)` to obtain all six results from the same pictured source. The modes are `ordered`, `bag` (same context, unordered distinct focal signs), `nearest` (all minimum sign-edit-distance forms), `context_only`, `frequency` and `abstain` (the original reader). Unknown signs remain distinguishable by their ink hashes. Longer focal views smooth toward shorter ones; when no focal or context view matches, the ordered arm returns the empirical FIT prior. All six modes return the same historical contextual record for a known spelling. The frequency control still follows this known-spelling rule.

## What the training material supports

The fit used 64,522 word occurrences, 13,144 pictured spellings and 6,265 lemma IDs on 12,549 lines in 63 components. For 56,250 occurrences, a different spelling that shares at least one sign carries the same edition lemma somewhere in FIT. For 39,103 occurrences, another such spelling carries the same complete analysis. Requiring the confirming spelling to come from a different FIT component reduces these counts to 28,864 and 10,484. These figures count available witnesses with the focal spelling excluded. They do not count predictions on unfamiliar words. [FIT-only qualification](../../references/evidence/tla_open_spelling/qualification.json) · [Original data receipt](../../references/evidence/tla_word_reading_data/preparation.json)

The fitted backoff state adds 5,768,917 bytes and 81,697 feature tables. With both model states and their fit receipts, the required model files total 10,361,127 bytes. Runtime code and Python dependencies are additional. Fitting took 17.42 seconds. The single-core job finished in 26.36 seconds including six fresh CLI checks, with 696,025,088 bytes peak cgroup memory and zero swap. Restore took 0.949 seconds on this workstation with warm filesystem caches. The warm ordered mode took 14.14 ms total on the first 16 original FIT lines and 1.12 ms on the one-word constructed probe. The shared six-mode call took 4.86 ms on that probe. Every single-mode CLI reproduced its expected complete JSON record, and the 16 known-input line results matched the old reader in every mode. [Fit receipt and per-mode timings](fit.json) · [Fitted counts](counts.json.gz)

The independent comparison uses an enrollment fixed before fitting. It measures lemma and analysis recovery on previously unseen word images, with separate counts for known forms and for unattested gold labels. [Assessment protocol](../../references/tla_open_form_assessment_protocol.md)
