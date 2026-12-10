# Reading several questions about one page

On 32 pictured English passages with three questions each, reusing the page's visual features reduced median CPU time per passage from **76.26 to 44.57 ms**. Each of the 96 answer spans and encoded PNGs matched the original reader. The ratio of summed per-passage median times was 1.78×, with a paired 95% interval of 1.72–1.84×. The first question took 26.88 versus 27.10 ms. Subsequent questions took 24.07 versus 7.83 ms. Each request group included opening the PNGs, preparing the page and encoding three answers. Both routes opened the passage file once. They used the same trained optical encoder and reader on one CPU thread, with one warmup document and five alternating passes. [Protocol](visual_page_reuse_protocol.md) · [Timings](evidence/visual_page_reuse/times.json)

The panel uses the first 32 eligible SQuAD development paragraphs in the archived order and the first three distinct questions about each. Both routes achieved **47/96 normalized exact answers and 55.92% mean word F1**. On the first passage the reader correctly answered “Who was the NFL Commissioner in early 2012?” with “Roger Goodell”. Asked which Super Bowl he spoke about, it returned “spectacular”; the references identify the 50th. The new route caches only the page features and recomputes attention and the span for every question. The reader can return an incorrect passage fragment even when the cached pixels match perfectly. [Per-question answers](evidence/visual_page_reuse/questions.json) · [SQuAD source and attribution](https://rajpurkar.github.io/SQuAD-explorer/)

Run two different questions on the same published page. The output directory must be new. The two PNGs contain **Lisbon** and **1822**, and both match the archived answer files byte for byte.

```bash
EXAMPLE=references/evidence/optical_passage_qa_v1/examples/reserved-correct
python -m scripts.read_page_questions --passage "${EXAMPLE}-page.png" \
  --question "${EXAMPLE}-1-question.png" --question "${EXAMPLE}-2-question.png" \
  --output portugal-answers
```

For typed-input support, training and input geometry, see the [model card](../models/optical_passage_qa/README.md).
