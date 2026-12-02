# Write an illustrated character history

Give the writer two images, a pictured question and a structured pictured entry. It produces one horizontal PNG of glyphs. The recurrent writer learned from 4,252 archived Chinese etymology entries and runs on CPU. Its source pointer can reproduce a previously unseen inscription at the input resolution. The learned decoder uses a 50-shape inventory for the surrounding Chinese or English caption.

From the repository root, run the complete pictured question for 言.

```sh
python -m scripts.write_pictured_origin_prose \
  --weights models/sourced_history/repeated.safetensors \
  --page models/sourced_history/examples/yan/page.png \
  --question models/sourced_history/examples/yan/question.png \
  --output /tmp/ilm-yan.png
```

Alternatively, supply `--question-text '請說明「言」的演變，並依次展示甲骨文、金文和小篆。'` in place of the question image. The CLI renders the text before inference. A page must use the 32-pixel structured layout read by `scripts.write_lexical_clause.read_page`. Use the saved page for an exact replay. The second checkpoint, `once.safetensors`, is the matched single-row comparison.

![Actual output for the pictured question about 言](examples/yan/answer.png)

On 64 held entries the writer gave 126/128 complete original-page answers per prompt language. For the English request to show only the oracle form, it gave 0/64 exact answers. Treat the sentences as source quotations in a learned caption format. The character 言 itself is a training-family example. [Training and evaluation](../../references/sourced_history_result.md) · [Original inputs and outputs from the first successes and failures](examples/)
