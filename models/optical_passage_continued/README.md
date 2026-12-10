# English optical reader after additional supervision

This checkpoint reads an aligned English passage PNG and a question PNG, selects an answer span, and returns its original pixels. It uses the same 235,587 trainable reader parameters and frozen 1,900,594-parameter visual word encoder as the original model. After 3,000 more training updates on the original SQuAD training questions, normalized exact answers increased from 2,705 to 2,776 on the primary 5,511-question panel. [Comparison and timing](../../references/optical_passage_continuation_result.md)

```bash
EXAMPLE=references/evidence/optical_passage_qa_v1/examples/reserved-correct
python -m scripts.answer_optical_passage_qa --model models/optical_passage_continued \
  --passage "${EXAMPLE}-page.png" --question "${EXAMPLE}-2-question.png" --output answer.png
```

The reader expects 32-pixel monochrome glyph cells with English word spacing, up to 192 passage words and 32 question words. It always selects a span and can produce a wrong date, name or fragment. [Original reader and data preparation](../optical_passage_qa/README.md)
