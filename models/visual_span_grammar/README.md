# A writer for pictured English sentence splits

This model reads one English sentence as a row or page of pictured words and writes two clauses if a learned rule matches. Each rule can bind a complete span of source ink, move it to a new position and write it more than once. Words introduced by a rule come from the fitted image atlas. When the grammar has no matching rule it returns the original sentence. The task is fixed at deployment. The model accepts space-separated word images on the repository's 32-pixel cell grid.

Run from the repository root with Python, NumPy, Pillow, PyTorch and safetensors installed.

```bash
python -m scripts.write_visual_spans \
  models/visual_span_grammar/examples/exact/0-source.png /tmp/ilm-span-answer.png
```

Choose a new output path. The model files are `grammar.json` and `literals.zip`. They contain 1,709 supported rules and 226 literal word images. All other visible word spans can be supplied by the new page. The `fixed` arm requires a span-length combination observed during training. The default `flexible` arm allows other lengths if the rule identifies its spans uniquely. [Inference code](../../ilm/visual_lm/span_image_writer.py) · [Rule learner](../../ilm/visual_lm/visual_span_grammar.py)

On 256 unseen source families, allowing new lengths raised exact reproduction of both source versions from 20 to 42 families. Some dataset targets contain grammatical defects. One reviewer judged 14 of the 42 original exact replies both grammatical and faithful. On 24 fresh natural etymology pages, the writer quoted the passage selected by a separate reader every time. The example directory preserves the first complete reference match and first miss in evaluation order, with both sources, both targets and their corresponding model-emitted images. [Measurements and limitations](../../references/visual_span_grammar_result.md)

The fit uses English Wikipedia examples from DiscoFuse, by Mor Geva, Eric Malmi, Idan Szpektor and Jonathan Berant, with text from Wikipedia contributors, CC BY-SA 3.0. The pictured model examples and training-derived material retain that attribution and licence. [DiscoFuse](https://github.com/google-research-datasets/discofuse) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
