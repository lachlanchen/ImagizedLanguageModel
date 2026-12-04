# Write a definition from a pictured English word family

This CPU model reads four rows of glyphs containing a derived word, its base, its signed affix and a definition of the base. It writes a new one-row definition image, one word at a time. On an internal review of 32 held families it produced nine complete definitions, including “having no toe” for *toeless*. Omitting the base definition increased the total to eleven. [Original answers and judgments](../../references/definition_count_assessment_result.md)

From the repository root, run the first reviewed development input through the ordered writer. Use a new or empty output directory.

```bash
python -m scripts.write_count_definition \
  references/evidence/definition_count_cli/dev/source.png \
  --mode ordered --out-dir /tmp/ilm-bellicoseness
```

The output contains `answer.png` and `answer.json`. This input returns “the quality of being bellicose” and stops at EOS. Switch to `--mode bag` to sort the supplied gloss words by their glyph shapes or `--mode plain` to omit them. The ordered sparse decoder is also available through `python -m scripts.write_sparse_count_definition IMAGE --model internal --out-dir DIR`. [Source and three development answers](../../references/evidence/definition_count_cli/dev) · [Test source and three answers](../../references/evidence/definition_count_cli/test) · [Deployment measurements](../../references/definition_count_cli_result.md)

To assign two pictured definitions to two pictured words, score both complete assignments.

```bash
example=models/definition_count_writer/examples/matching
python -m scripts.match_count_definitions \
  --sources "$example/source-1.png" "$example/source-2.png" \
  --definitions "$example/definition-1.png" "$example/definition-2.png"
```

The preferred definition numbers are `[2, 1]`, by 46.47 bits. Across 532 disjoint pairs of words from different families sharing the same affix, the ordered writer assigned 431 correctly, tied on three and assigned 98 incorrectly. [Original images and scores](examples/matching) · [Pair selection](../../references/definition_count_pairing_protocol.md)

The same command accepts `--explain` to show the contribution of each pictured target word and EOS to the assignment. In 212 sibling pairs with the same base and gloss, the ordered writer assigned 172 pairs correctly. The first development example gives the evidence definition to *argument* and the person definition to *arguer*. [Sibling examples and usage](../../references/definition_count_same_base_result.md)

## What the tables learn

English Wiktionary via Kaikki supplies the formation and Princeton WordNet 3.0 supplies the definitions. Within the earlier public training corpus, this experiment separated connected lexical families and removed complete target definitions shared across splits. The three tables learned from 6,139 pictured requests and 10,159 distinct within-request senses in 16.06 seconds on one core. The input alphabet uses the primary 24-by-16 glyph cells. Inputs with other fonts or arbitrary page layouts require a separate optical front end. [Data construction](../../references/evidence/definition_count_data/preparation.json) · [Method](../../references/definition_count_writer_protocol.md) · [Fit receipt](fit.json)

At each step the model counts which word or source position followed up to two preceding actions, both globally and for the pictured affix. It sums the probability of every address that yields the same word image. An additional glyph distribution gives every supported finite spelling positive probability. Greedy writing ends on EOS or at 48 decisions. Repetition and capped answers are included in the scores. The full project payload for the three dense modes is 3.95 MB, excluding installed dependencies. [Probability check against explicit path sums](../../references/definition_count_likelihood_audit.md) · [Cold and warm CPU measurements](../../references/definition_count_cli_result.md)

The two masked model reviewers assessed every authentic retained sense. All nine complete ordered replies differed from every whole training answer and from their supplied base gloss. Five contained a word seen on the source page and absent from the training answers. Lexicalized senses remain difficult. For *redoubtable* the model produced “capable of being redoubt”. The larger model and the prospective 8B comparison use a separate training state and separate panels. [Language results](../../references/definition_count_writer_result.md) · [Full-data model](../full_definition_count/README.md)
