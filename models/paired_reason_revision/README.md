# Visual writers trained on a change of cause

Two 509,544-parameter recurrent networks read aligned English word images. Their output bank contains training word images and the writer can also copy a word from the page or question. Both fits use the same atlas. The weights are research checkpoints. Each writer supplied one complete answer in sixteen and neither handled both versions of a headword. The pictured example below was selected by its fixed position (second) and displays an error. [All original answers and scores](../../references/paired_reason_revision_result.md)

![Original model reply for henid](examples/henid/answer.png)

From the repository root, run the following command to reproduce the saved original reply.

```sh
python -m scripts.write_natural_reason --arm paired \
  --page models/paired_reason_revision/examples/henid/page.png \
  --question models/paired_reason_revision/examples/henid/question.png \
  --output /tmp/henid.png
```

Use the supplied hypothetical page with the same pictured question to reproduce the second answer. Source text and derived images are attributed to Wiktionary contributors through Kaikki and Wiktextract under CC BY-SA 4.0. [Dataset card](../../datasets/ilm_etym/origin_reasons/README.md)
