# Two usages of 言

The two published cue writers each received the same pictured headword and one pictured sentence. The first sentence describes a person leaving a meeting without saying a word. The second describes a person speaking frankly about a plan. These author-written examples were selected before training and sit outside the dictionary assessment. [Original input images and previous writer](../../../visual_usage_writer/examples/yan/README.md)

| Chinese input | Training with genuine cues | Training with exchanged cues |
|---|---|---|
| 他一言不發，默默離開了會場。 | The answer begins “to disk to stake something” and continues to the 192-glyph limit. [Full original strip](utterance/genuine/answer.png) | “to stay; to send”, followed by the learned end event. [Full original strip](utterance/exchanged/answer.png) |
| 他直言這個計畫還不成熟。 | “dust”, followed by the learned end event. [Full original strip](speaking/genuine/answer.png) | “to distrate; to comple”, followed by the learned end event. [Full original strip](speaking/exchanged/answer.png) |

All four answers missed the intended sense. On the second sentence the genuine-cue writer gave the highest cue score to “student” and emitted four glyphs spelling “dust”. The cue prediction and the generated answer can diverge. The readings above use Latin letters for visually identical Latin and Cyrillic shapes. Each PNG is the original output of a separate CPU invocation. [Genuine trace](speaking/genuine/trace.json) · [Exchanged trace](speaking/exchanged/trace.json)

To reproduce the genuine-cue response to the second sentence from the repository root, run

```sh
python -m scripts.write_visual_cue \
  --model models/visual_cue_writer/genuine \
  --head models/visual_usage_writer/examples/yan/speaking/head.png \
  --example models/visual_usage_writer/examples/yan/speaking/example.png \
  --output /tmp/ilm-yan-cue.png
cmp /tmp/ilm-yan-cue.png models/visual_cue_writer/examples/yan/speaking/genuine/answer.png
```
