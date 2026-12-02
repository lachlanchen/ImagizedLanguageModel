# Optical apply-or-keep gates

Each gate decides whether to apply a replacement from the frozen 45-rule English image editor. Both scan the original word images for the longest admitted phrase. Rejecting a match copies the entire original phrase and advances past it. Neither decision changes the later candidate positions.

```python
from PIL import Image
from ilm.visual_lm.contextual_rewrite import ContextualRewrite

gate = ContextualRewrite("models/grounded_optical_rewrite/rules.zip",
                         "models/contextual_optical_edit", "context")
with Image.open("page.png") as page:
    output, edits = gate.rewrite(page)
output.save("reply.png")
```

Use `"rule"` for the rule-identity model. The input uses the parent editor's 32-pixel aligned glyph layout. Each accepted edit is a triple giving its zero-based source word offset, number of source words and number of replacement words. The return image preserves the input layout when every candidate is rejected.

The two NPZ files contain separate double-precision weights, intercepts, median logit thresholds, feature vocabularies and the required parent-rule digest. Each arm uses unscaled binary features and L2 logistic regression with C=1. The context arm sees the two preceding and two following word images, each neighbor's first and last glyphs, source boundaries and rule-specific interactions. Word and glyph identities come from their pixels.

The training unit is an occurrence paired with a human reference. An exact aligned replacement supplies an apply label. An equal alignment covering the phrase supplies a keep label. Other alignments are censored. Calibration uses each original longest-match opportunity once, including opportunities with only censored references. A score exactly equal to the median receives an edit. [Training receipt](../../references/evidence/contextual_optical_edit/fit.json) · [Protocol](../../references/contextual_optical_edit_protocol.md)

Rebuild from the frozen parent training archive, PNG hash manifest, split, rules and training vote recount in a clean checkout with `PYTHONDONTWRITEBYTECODE=1 python3 -B -m scripts.fit_contextual_optical_edit`. The learned gates are derived from ASSET by Alva-Manchego et al. (ACL 2020) and are distributed under CC BY-NC 4.0. [Parent model and upstream attribution](../grounded_optical_rewrite/README.md) · [License](LICENSE)

## Fresh pictured sentences

On 64 eligible WikiSplit passages, the phrase-only gate made 21 useful and seven damaging edits. The context gate made 13 useful and four damaging edits. Its smaller coverage missed the registered criterion. Both gates are optional in the sentence editor. The output below reproduces the context gate's complete page on the first assessed source.

![First assessed context-gate output](examples/teams/context.png)

```sh
python -m scripts.rewrite_pictured_sentence --gate context \
  --input models/contextual_optical_edit/examples/teams/page.png --output /tmp/teams.png
```

Switch to `--gate rule` for the phrase-only fit. [All reviewed replies, resource profile and boundaries of the result](../../references/contextual_optical_edit_result.md)
