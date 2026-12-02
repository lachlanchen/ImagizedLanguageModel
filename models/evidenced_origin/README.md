# Pictured word-origin writers

The four checkpoints read one question strip and an aligned lexical page, each in 32-pixel glyph cells. Output is a strip of glyph images. The recurrent writer can reuse a source row, emit shapes from a fixed 2,611-glyph training atlas, and stop. Both English and Chinese prompts request an answer in the English dictionary's terminology. The four training conditions are documented in the [comparison and failure analysis](../../references/evidenced_origin_result.md). Wiktionary source records retain the [upstream attribution and licence](../../datasets/ilm_etym/).

Replay the first successful English example with the weights that generated it.

```sh
python -m scripts.write_pictured_origin_prose --weights models/evidenced_origin/supported_expanded.safetensors --page models/evidenced_origin/examples/0-pass/page.png --question models/evidenced_origin/examples/0-pass/question.png --output /tmp/ilm-origin.png
```

The example directory also contains the first failed full-answer example in each prompt language. Unseen instructions frequently select the wrong information. The narrow supported model is the strongest measured writer when fed four familiar requests.
