# Two usages of 言

These author-written sentences exercise the CPU image-to-image interface with no candidate definitions. The first uses 言 in the expression for saying nothing. The second uses 直言 for speaking frankly. Each row links the exact input and answer images.

| Pictured example | Generated strip |
| --- | --- |
| [他一言不發，默默離開了會場。](utterance/example.png) | [Raw answer](utterance/answer.png) |
| [他直言這個計畫還不成熟。](speaking/example.png) | [Raw answer](speaking/answer.png) |

Both answers read “to stay; to be a staind” and ended after 23 glyphs. The two answer files are byte-identical. The model missed the intended sense in both sentences. Latin readings are used here for shapes shared by Latin and Cyrillic letters. The model was trained to write modern English glosses from Chinese usage. Historical forms and their dates require a separate source-grounded task.

In a separate constrained reading the writer saw the same two pictured choices for each example, [“a word or utterance”](choices/utterance.png) and [“to speak frankly”](choices/speaking.png), in that order. It selected “to speak frankly” twice. The usage changed the scores, but the two choices stayed the same. This pair is an illustration selected by the author. [First score vector](utterance/selection.json) · [Second score vector](speaking/selection.json)

To reproduce the second answer from the repository root, run

```sh
python -m scripts.picture_usage_request --headword 言 --example '他直言這個計畫還不成熟。' --directory /tmp/ilm-yan
python -m scripts.write_visual_usage --head /tmp/ilm-yan/head.png --example /tmp/ilm-yan/example.png --output /tmp/ilm-yan/answer.png
cmp /tmp/ilm-yan/answer.png models/visual_usage_writer/examples/yan/speaking/answer.png
```
