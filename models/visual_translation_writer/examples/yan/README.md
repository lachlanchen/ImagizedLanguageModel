# Translating two sentences containing 言

Both sentences were written as examples before this translator was trained. The same source PNGs previously served in a word-sense experiment. Here the request is to translate the entire pictured sentence into English. Each answer below is the readback of an original output strip. All four stopped by emitting EOS.

| Pictured Chinese sentence | Free writer | Writer with translation memory |
| --- | --- | --- |
| [他一言不發，默默離開了會場。](utterance/source.png) | [He was a speaking and silent.](utterance/free.png) | [He went away without saying a word.](utterance/hybrid.png) |
| [他直言這個計畫還不成熟。](speaking/source.png) | [He is always not to probable the picture.](speaking/free.png) | [He is not common sense.](speaking/hybrid.png) |

On the first sentence the memory-assisted writer conveyed departure and silence. It omitted the venue. The entire answer matches the closest training translation, Tatoeba row 10112. On the second sentence, both replies missed the statement that the plan was still immature. Neither free reply nor the second memory-assisted reply occurred as a whole English image in the fit inventory. These author-selected examples are separate from the 32-source masked assessment. [First memory trace](utterance/hybrid.json) · [Second memory trace](speaking/hybrid.json)

For a new sentence, run the following command from the repository root. It renders the typed source, runs the independent visual writer locally and saves both the native output and its readback. The readback records visually ambiguous letters.

```sh
python -m scripts.translate_visual_text '他直言這個計畫還不成熟。' \
  --mode hybrid --input-png source.png --output answer.png --readback answer.json
```
