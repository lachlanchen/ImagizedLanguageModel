# What does 言 mean in these two sentences?

![Original English reply generated from the first 言 usage](utterance/planned.png)

This is the planner's original 25-cell output. Two author-written sentences went through the released CPU image-to-image interface in separate calls. In 他一言不發，默默離開了會場。, 一言 refers to a single word or utterance. In 他直言這個計畫還不成熟。, 直言 means to say something frankly.

| Chinese input image | Word-and-frame writer | Whole-definition retrieval |
| --- | --- | --- |
| [他一言不發，默默離開了會場。](../../../visual_usage_writer/examples/yan/utterance/example.png) | [Original answer](utterance/planned.png) | [Original answer](utterance/retrieval.png) |
| [他直言這個計畫還不成熟。](../../../visual_usage_writer/examples/yan/speaking/example.png) | [Original answer](speaking/planned.png) | [Original answer](speaking/retrieval.png) |

The planner wrote “to say; to speak; to talk” on both inputs. This captures the act of speaking in the second sentence but leaves out frankness. It misses the nominal use in 一言. Retrieval returned “spoken language; speech” twice. Both systems reused entire training definitions. The original neural writer produced “to stay; to be a staind” twice on these same input files. These illustrative sentences were chosen before the new model was fitted and are separate from the masked meaning assessment. [Original neural answers](../../../visual_usage_writer/examples/yan/README.md)

To reproduce the first planned strip from the repository root, run

```sh
python -m scripts.write_usage_planner \
    --head models/visual_usage_writer/examples/yan/utterance/head.png \
    --example models/visual_usage_writer/examples/yan/utterance/example.png \
    --output /tmp/ilm-yan-planned.png
cmp /tmp/ilm-yan-planned.png models/visual_usage_planner/examples/yan/utterance/planned.png
```
