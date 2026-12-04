# Read an English headword from print

Give the reader a tight image crop of one horizontal, lowercase English word in proportional print. The command returns its spelling, a proposed base and marked affix, and the first indexed WordNet sense of that base when available. A successful lookup produces a four-row input page for the definition writer. The JSON record identifies the morphological rule, a training example that supports it, and the WordNet address used to write the page.

From the repository root, run the following command with a new or empty output directory.

```bash
python -m scripts.define_from_scan models/pictured_head_analysis/examples/proportional/starkly.png \
    --mode pooled --early --out-dir /tmp/ilm-printed-starkly
```

The supplied example is a newly typeset training word. The actual output reads *starkly*, *stark*, *-ly* and the first adjective sense at WordNet offset 00556881. The bottom line defines *stark*. The output directory contains the proposed spelling, base and affix as separate PNGs, the assembled page, and the machine-readable analysis. [Input crop](../models/pictured_head_analysis/examples/proportional/starkly.png) · [Returned page](../models/pictured_head_analysis/examples/proportional/page.png) · [Complete response](../models/pictured_head_analysis/examples/proportional/analysis.json)

## Reading modes

| Mode | How the reader selects an answer |
|---|---|
| `greedy` (default) | Select the strongest symbol at each optical frame, collapse repeats and blanks, then analyze the spelling. |
| `beam` | Rescore distinct candidate spellings by summing all the optical paths that produce each. Analyze the most probable candidate. |
| `pooled` | Sum candidate probabilities for each proposed base and affix, then report the strongest spelling in the winning group. |
| `literal` | Use the greedy spelling and restrict morphology to literal affix removal. |

For `beam` or `pooled`, `--early` computes the full probability of the greedy spelling first. If it exceeds one half, that spelling and its analysis are determined. Otherwise the reader performs the regular search. Use `--analysis-only` to stop after writing the spelling and any recovered base and affix. [Proof and numeric checks](../references/wordstrip_ctc_mass_certificate.md)

The optical network reads grayscale ink using 26 lowercase letter classes and a blank. Its morphological reader supports spellings one to sixteen letters long. Supply the crop yourself. The result can preserve an incorrect optical spelling or propose a plausible alternative formation. The fixed book assessment measures spelling and morphology against an addressed entry. A free definition of the derivative has a separate meaning assessment. [Book source coverage](../references/printed_derivative_heads_result.md) · [Morphology model and weights](../models/pictured_head_analysis/README.md)

## Performance on original book crops

Across the two splits the default reader recovered 68/69 unseen spellings and 40/69 full analyses. The certificate and full pooled search returned identical analyses on every observed crop. Ordinary greedy reading was fastest among the measured methods. [Evaluation, timings and original-output examples](../references/printed_head_reading_result.md)
