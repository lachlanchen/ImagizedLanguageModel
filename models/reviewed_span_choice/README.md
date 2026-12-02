# Choosing between pictured English answers

The writer reads an aligned English sentence image and emits a grayscale answer. Its parent grammar proposes up to sixteen different ways to place pictured phrases into two sentences. The chooser scores each proposal for grammar and fidelity to the source. Introduced words come from the parent’s visual vocabulary, and copied words retain their input ink. A page to which no rule applies is returned as a quotation. [Parent model and input format](../visual_span_grammar/README.md)

Run the writer from the repository root with a new output filename.

```bash
python -m scripts.write_visual_spans --arm reviewed \
  models/visual_span_grammar/examples/exact/0-source.png /tmp/reviewed-answer.png
```

The selector uses sixteen source and output measurements including retained words and adjacencies, repeated ink, relative clause length, sentence openings and the probabilities of newly joined words. Its neighboring-word counts were trained on 32,699 English Wikipedia source sentences. The two logistic predictors learned from 144 proposed answers to 72 other Wikipedia sentences. Each answer received separate grammaticality and meaning judgments from two masked model readers. The predictors use the mean judgments per axis. Selection maximizes the sum of log predicted probabilities. The deployed writer needs the compressed chooser and its parent grammar and literal atlas. [Weights](chooser.json.gz) · [Method and trial](../../references/reviewed_span_choice_protocol.md) · [Original test outputs](../../references/evidence/reviewed_span_choice/answers.zip)

The source text is by Wikipedia contributors. The pictured materials use automatic splits from DiscoFuse (CC BY-SA 3.0) and revisions from WikiSplit (CC BY-SA 4.0). The model’s task is English sentence splitting on the project’s cell-aligned pages. [Source data and attribution](../../datasets/visual_split_alternatives/README.md)

On 32 new pictured sources the learned choice changed nine replies. The two held reviewers credited both grammatical sentences and preserved meaning on 10/32 replies, against 8/32 with the parent. There were three gains and one loss. This fell short of the prespecified four-answer improvement. The parent retains its default status. Among the first changed cases, a return to St Charles gained a complete second clause. A later output omitted the subject and auxiliary of a passive and left unclear which object had been moved. [First credited improvement](examples/first_gain_reviewed.png) · [First loss](examples/first_loss_reviewed.png) · [Original sources and parent replies](examples/selection.json) · [All outcomes](../../references/evidence/reviewed_span_choice/result.json)
