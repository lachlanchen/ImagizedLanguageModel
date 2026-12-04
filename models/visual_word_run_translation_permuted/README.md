# Masked translation with reassigned spelling images

This matched control uses the same complete native English word images as the genuine writer. A fixed permutation assigns each non-EOS word another word’s spelling features. The model draws the selected word’s original tiles. The two fits share their initial trainable tensors, bilingual examples, target identities, masked training positions and update schedule. [Genuine writer and image interface](../visual_word_run_translation/README.md) · [Matched protocol](../../references/visual_word_run_spelling_control_protocol.md)

```sh
python -m scripts.write_visual_word_run_translation \
    --model models/visual_word_run_translation_permuted \
    --source source.png --output answer.png --trace decisions.json --passes 4
```

The fit receipt binds the learned weights and the assigned spelling table. The shared comparison checks the initial tensors, complete paired training ledgers and the spelling-feature multiset. [Control fit](fit.json) · [Paired accounting](../visual_word_run_translation/comparison.json)
