# What the trained writers produce for 言

Both images below are free answers to the pictured sentence 他直言這個計畫還不成熟。 In this sentence 直言 means to speak frankly. The broad writer ends with “to stay; to state”. The repeated-dictionary writer ends with “to start; to stake a state”. Each writer gives its same answer, pixel for pixel, to the separate sentence 他一言不發，默默離開了會場。, where 一言不發 means to say nothing. Neither reply makes the distinction between the usages. These two author-selected cases are separate from the masked assessment. [Original pictured inputs](../../../visual_usage_writer/examples/yan/README.md) · [Lengths, end events and SHA-256 digests](traces.json)

**Broad dictionary**

![Native broad-writer answer for speaking frankly](broad_speaking.png)

**Repeated dictionary**

![Native repeated-writer answer for speaking frankly](repeated_speaking.png)

Reproduce the broad writer’s answer from the repository root with one CPU thread.

```bash
python -m scripts.write_visual_usage \
  --model models/visual_dictionary_writer/broad --mode conditioned \
  --head models/visual_usage_writer/examples/yan/speaking/head.png \
  --example models/visual_usage_writer/examples/yan/speaking/example.png \
  --output /tmp/ilm-yan-broad.png
cmp /tmp/ilm-yan-broad.png models/visual_dictionary_writer/examples/yan/broad_speaking.png
```
