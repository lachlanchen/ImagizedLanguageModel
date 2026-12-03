# Reading a printed question about the historical forms of 言

A change of typeface can make the released historical writer choose the wrong instruction. On a known page for 言, matching printed question cells to unlabelled examples of familiar ink recovered correct answers in every tested alternative face. The hardest condition, Chinese UKai, still produced the correct historical answer on only 14 of 96 requests. The correction acts on the question. The writer reads historical specimens from the supplied page and emits the requested specimens and caption as image cells. [Registered comparison](visual_history_prompt_face_protocol.md) · [Original catalogue page](evidence/history_prompt_face/page.png)

| Request language and typeface | Original exact / 96 | With optical matching / 96 | Paired gains / losses | Entire frames correct, before / after, of 10 |
|---|---:|---:|---:|---:|
| English, training renderer | 63 | 63 | 0 / 0 | 1 / 1 |
| English, DejaVu Serif | 12 | 46 | 46 / 12 | 0 / 0 |
| English, DejaVu Sans Mono | 12 | 52 | 52 / 12 | 0 / 1 |
| Chinese, training renderer | 36 | 36 | 1 / 1 | 3 / 3 |
| Chinese, AR PL UKai | 0 | 14 | 14 / 0 | 0 / 0 |
| Chinese, AR PL UMing | 0 | 37 | 37 / 0 | 0 / 2 |

Each exact answer reproduced all required source-derived pixels and stopped. Every font covered its full question set. The 96 assignments in each language share ten question frames. Each alternative face met the registered ten-percentage-point gain, with unchanged native totals in both languages. Four Chinese native answers changed, including one correct answer lost and another gained. The six conditions reuse one structured page and previously used wording. They measure the ability to read aligned printed requests in different faces. [All 576 question conditions and original output identifiers](evidence/history_prompt_face/trials.json) · [Frame and route counts, font and model hashes](evidence/history_prompt_face/result.json)

The first UMing gain asked “我只想看一個 甲骨文 的字形圖例，請略過 金文。” The source is entry E07105. The intended answer carries its oracle specimen J04903 and omits its bronze specimen B02975. The normalized question produced the exact oracle reply. A separate run from the saved UMing PNG through the command-line writer reproduced the same answer file byte for byte. [Printed request](evidence/history_prompt_face/uming-question.png) · [Original reader’s reply](evidence/history_prompt_face/uming-original-answer.png) · [Reply after optical matching](evidence/history_prompt_face/uming-normalized-answer.png)

To use the correction on an aligned question image, write a new normalized strip and supply it to the calibrated writer. Both commands run on a CPU. The experiment archive contains 588 unique images, including original requests, replies and references. Twelve distinct chosen instructions were executed on the actual frozen writer. [Images](evidence/history_prompt_face/images.zip) · [Historical writer and data provenance](../models/page_inventory/README.md)

```bash
python -m scripts.normalize_history_question references/evidence/history_prompt_face/uming-question.png normalized.png
python -m scripts.write_character_history --page references/evidence/history_prompt_face/page.png --question normalized.png --output yan-reply
```
