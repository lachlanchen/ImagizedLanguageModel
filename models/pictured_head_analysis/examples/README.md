# Reading a derivative from its headword image

Run the reader on the original image of *educator* from the repository root with the WordNet archive installed as described in the [model card](../README.md).

```bash
python -m scripts.define_from_head models/pictured_head_analysis/examples/test-gain/head.png --out-dir /tmp/ilm-educator
```

The reader returns *educate* and *-or*. It restores the final *e* using a spelling rule witnessed in training, then looks up the first indexed WordNet sense of *educate*. The four rows of `page.png` contain the head, proposed base, proposed affix and that base sense. The evidence for the spelling rule and the WordNet address are in `analysis.json`. [Head image](test-gain/head.png) · [Returned page](test-gain/page.png) · [Analysis](test-gain/analysis.json)

These are the first gain and first loss on each split against literal affix stripping, in the original order among families outside the earlier lexical graph.

| Head image | Joint reader | Supplied analysis | Returned page |
|---|---|---|---|
| [drippily](dev-gain/head.png) | drippy + -ly | drippy + -ly | [Page](dev-gain/page.png) |
| [abranchiate](dev-loss/head.png) | abranchial + -ate | a- + branchiate | [Returned](dev-loss/page.png) · [Supplied](dev-loss/attested-page.png) |
| [educator](test-gain/head.png) | educate + -or | educate + -or | [Page](test-gain/page.png) |
| [radiobiologist](test-loss/head.png) | radiobiology + -ist | radio- + biologist | [Returned](test-loss/page.png) · [Supplied](test-loss/attested-page.png) |

Literal stripping abstained on both gains and recovered the supplied analysis on both losses. Each returned base takes the reader to a specific WordNet entry, so choosing a different base also changes the wording offered to the definition writer. The two matching pages reproduce the original bytes. [Independent assessment](../../../references/derivative_head_assessment_result.md) · [CLI replay](replay.json)

Formation data are credited to English Wiktionary contributors via Kaikki/Wiktextract under CC BY-SA 4.0. The pictured base definitions are from Princeton WordNet 3.0. [Attribution and source selection](../../../references/affix_definition_data_result.md) · [WordNet license](../../../references/evidence/affix_definition_data/WORDNET-LICENSE.txt)
