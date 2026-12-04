# Reading an unfamiliar Egyptian spelling from native sign images

Give the reader a word-spaced Egyptian PNG to obtain an edition lemma ID, transliteration, part of speech and grammatical gloss at each nonempty word. On a spelling it knows, the reader returns the original contextual reader’s complete word record. On a new spelling, it considers all 12,896 analyses attested in FIT. It scores the pictured signs, their order and up to two nearby pictured words on either side. The attached dictionary record describes the predicted lemma and may include several senses or an explicit missing status. [Estimator and controls](../../references/tla_open_spelling_protocol.md) · [Original contextual reader](../tla_contextual_reader/README.md)

## Reading accuracy on unseen spellings

The ordered reader recovered more edition lemma IDs than the unordered sign bag in both cohorts. **Nearest spelling recovered the most lemma IDs in each cohort**, so the ordered reader failed its registered requirement to outperform both controls. All six conditions preserved the complete original records on all 2,578 known-word occurrences. [Signed assessment](../../references/evidence/tla_open_form_assessment/result.json) · [Per-word scores](../../references/evidence/tla_open_form_assessment/scores.jsonl.gz)

| Outcome on unseen pictured words | Development (330) | Test (331) |
|---|---:|---:|
| Correct lemma ID, ordered runs | 88 | 98 |
| Correct lemma ID, nearest spelling | 111 | 114 |
| Correct lemma ID, unordered bag | 54 | 44 |
| Correct lemma ID, context only / frequency / original abstention | 0 / 0 / 0 | 0 / 0 / 0 |
| Complete correct analysis, ordered runs | 37 | 34 |
| Correct lemma ID with qualifying stored German wording, ordered runs | 25 | 36 |

On development, the ordered reader gained 18 correct IDs over nearest spelling and lost 41. On test it gained 25 and lost 41. The differences with equal weight per source component were −5.96 percentage points (95% interval −10.17 to −1.39) and −4.78 points (−9.50 to −0.0083). Against the bag, the corresponding differences were +9.26 points (+4.94 to +13.60) and +15.43 points (+9.87 to +20.48). A dictionary wording here is retrieved through an ID; these scores address word reading and do not measure sentence translation. [Registered comparison and interval method](../../references/tla_open_form_assessment_protocol.md)

The correct lemma ID was absent from the FIT inventory on 105 development and 103 test occurrences. Among unseen spellings whose correct ID was in FIT, the ordered reader recovered 88/225 and 98/228. Only nine unseen words contained a sign shape absent from FIT (five development, four test); none received the correct lemma ID. The independent recount recovered every paired cell and interval from the publisher’s original word addresses. The specimen ledger identifies the first ordered gain and loss against nearest spelling in source order for each split. [Full report](../../references/tla_open_form_assessment_result.md) · [Original-address recount](../../references/evidence/tla_open_form_assessment/recount.json) · [Specimen ledger and crop addresses](../../references/evidence/tla_open_form_assessment/specimens.json) · [Replayed examples](examples/unseen/README.md)

On a separate panel of 48 unseen words, the ordered reader chose the correct edition lemma on 19. Qwen3-VL 8B saw the line, focal crop and the reader’s top eight candidates in shuffled order. It chose the correct ID on eight words, all among the reader’s 19 successes. The correct ID appeared in the list on 27/48. Across the 48 requests, the restored CPU reader took 0.256 seconds in total. Adding request preparation and the GPU reranker brought the total to 76.362 seconds on this workstation. [Paired results and timing breakdown](../../references/tla_open_form_qwen_result.md)

## Run the reader

From the repository root, use Python with Pillow, NumPy and RapidFuzz. The input is a 32-pixel-high grayscale PNG of native square sign cells. White cells separate words and count toward the reported physical offsets. The following example uses a constructed six-sign strip formed by repeating the first FIT word. It exercises the unseen-spelling route and has no edition gold label. [Input PNG](fit_probe.png)

```sh
python -m scripts.read_tla_open_spelling \
  --source models/tla_open_spelling_reader/fit_probe.png \
  --mode nearest --output reading.json
```

`--mode nearest` selects the mode with the highest lemma accuracy across the full development and test cohorts. Use `--mode ordered` to inspect the sign runs and neighboring words used by the ordered reader. The examples show its first correct and incorrect reading on an unseen spelling in each cohort. [Original lines and ordered readings](examples/unseen/README.md)

`words[i].predicted` contains the four marginal winners. `joint_map` is the highest-probability attested tuple; its fields can differ from the marginal winners. For a new spelling, `candidates` and each list in `marginals` show the top eight with probabilities normalized over the full inventory. `confidence` reports the winning probability for each field and for the joint tuple. A candidate’s address identifies a genuine training occurrence. The evidence records give the matched sign runs or neighboring words, their FIT counts and their first training addresses. A nearest-spelling result also reports edit distance, tie count and an original witness. A reported probability describes the estimator’s distribution; its interpretation as a success probability depends on calibration. [Native CLI](../../scripts/read_tla_open_spelling.py) · [Runtime](../../ilm/tla_open_spelling.py)

The Python interface is `OpenReader.load(directory).predict(png_bytes, mode)`. Use `predict_all(png_bytes)` to obtain all six results from the same pictured source. The modes are `ordered`, `bag` (same context, unordered distinct focal signs), `nearest` (all minimum sign-edit-distance forms), `context_only`, `frequency` and `abstain` (the original reader). Unknown signs remain distinguishable by their ink hashes. Longer focal views smooth toward shorter ones; when no focal or context view matches, the ordered arm returns the empirical FIT prior. All six modes return the same historical contextual record for a known spelling. The frequency control still follows this known-spelling rule.

## What the training material supports

The fit used 64,522 word occurrences, 13,144 pictured spellings and 6,265 lemma IDs on 12,549 lines in 63 components. For 56,250 occurrences, a different spelling that shares at least one sign carries the same edition lemma somewhere in FIT. For 39,103 occurrences, another such spelling carries the same complete analysis. Requiring the confirming spelling to come from a different FIT component reduces these counts to 28,864 and 10,484. These figures count available witnesses with the focal spelling excluded. They do not count predictions on unfamiliar words. [FIT-only qualification](../../references/evidence/tla_open_spelling/qualification.json) · [Original data receipt](../../references/evidence/tla_word_reading_data/preparation.json)

The fitted backoff state adds 5,768,917 bytes and 81,697 feature tables. With both model states and their fit receipts, the required model files total 10,361,127 bytes. Runtime code and Python dependencies are additional. Fitting took 17.42 seconds. The single-core job finished in 26.36 seconds including six fresh CLI checks, with 696,025,088 bytes peak cgroup memory and zero swap. Restore took 0.949 seconds on this workstation with warm filesystem caches. The warm ordered mode took 14.14 ms total on the first 16 original FIT lines and 1.12 ms on the one-word constructed probe. The shared six-mode call took 4.86 ms on that probe. Every single-mode CLI reproduced its expected complete JSON record, and the 16 known-input line results matched the old reader in every mode. [Fit receipt and per-mode timings](fit.json) · [Fitted counts](counts.json.gz)

The independent comparison uses an enrollment fixed before fitting. It measures lemma and analysis recovery on previously unseen word images, with separate counts for known forms and for unattested gold labels. [Assessment protocol](../../references/tla_open_form_assessment_protocol.md)

## Isolated CPU replay

Twelve fresh CLI processes reproduced all 48 frozen word records across the six modes on the first full line containing an unseen spelling in each cohort. The development line has five known and two new spellings; the first qualifying test line has just one word, an unseen spelling. Candidate probabilities, dictionary records, winners, confidence, source addresses and witnesses all matched. Each input was the original complete line PNG. Selection and verification used only source images and the sealed predictions. [Per-call receipt, original PNG addresses and hashes](../../references/evidence/tla_open_spelling_cli/replay.json)

The isolated project bundle contains 10,384,999 bytes of runtime code, model states and receipts. Its Python 3.10 environment uses NumPy 2.2.6, Pillow 10.4.0 and RapidFuzz 3.14.5; their installed distributions occupy a further 93,728,806 bytes including package data. An initial isolated launch omitted the user-site RapidFuzz installation and exited during import. The verified bundle exposes precisely these three distributions and checks the versions before the CLI runs. Fresh model restore took 1.594 seconds. The following medians use five warm calls after one warmup per mode, with one pinned CPU and warm filesystem caches. Fresh CLI times include startup, model restoration, PNG input and complete JSON serialization. [Replayer and exact file list](../../scripts/replay_tla_open_spelling.py)

| Mode | Warm development line, ms | Warm test line, ms | Fresh CLI development / test, s |
|---|---:|---:|---:|
| Ordered | 5.019 | 2.296 | 1.859 / 1.674 |
| Nearest spelling | 9.267 | 4.340 | 1.501 / 1.459 |
| Bag | 4.984 | 2.061 | 1.572 / 1.632 |
| Context only | 5.024 | 1.589 | 1.640 / 1.823 |
| Frequency | 4.536 | 1.523 | 1.549 / 1.570 |
| Original abstention | 2.065 | 0.204 | 1.564 / 1.544 |
