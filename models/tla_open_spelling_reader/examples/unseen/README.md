# Reading a new Egyptian spelling

Each page displays the original pictured line, every native word, the predicted lexical and grammatical fields, German dictionary wording when available, and the leading lemma probabilities. Follow the linked focal word to see the first correct or incorrect unseen spelling in each split’s publisher order. Each line was rerun through the public CPU reader and the interlinear renderer.

| Source and focal word | Reading | Predicted lemma | Edition lemma | Model probability |
|---|---|---:|---:|---:|
| [tla:earlier_egyptian:3738/word/4](dev_correct.html#word-4) | Correct | 20120 | 20120 | 54.2% |
| [tla:earlier_egyptian:1408/word/0](dev_incorrect.html#word-0) | Incorrect | 450266 | 184990 | 8.8% |
| [tla:earlier_egyptian:2018/word/6](test_correct.html#word-6) | Correct | 157060 | 157060 | 31.5% |
| [tla:earlier_egyptian:1752/word/0](test_incorrect.html#word-0) | Incorrect | 90940 | 47180 | 30.3% |

The probabilities are model estimates. Each dictionary entry belongs to the predicted lemma and can contain multiple editorial wordings. The Egyptian word and sentence images derive from the Earlier and Late Egyptian premium editions of the Thesaurus Linguae Aegyptiae, CC BY-SA 4.0. [Contributors and source editions](../../../../references/tla_open_form_data_result.md) · [Native replay](replay.json)

From the repository root, run the following command to reproduce the first listed page with Python, the model dependencies and lxml.

```sh
python -m scripts.explain_tla_open_form --source models/tla_open_spelling_reader/examples/unseen/dev_correct.png --output reading.html
```
