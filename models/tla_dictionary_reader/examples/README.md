# Reading a word beside its dictionary spelling

The linked rows show the first gain and first loss against the fitted nearest-spelling reader, in publisher order within each previously studied split. Each page includes the complete pictured line and the actual dictionary spelling and record used for the suggestion. The edition ID in this table came from the separately joined annotation.

| Source word | Change | Training suggestion | Dictionary suggestion | Edition ID |
|---|---|---:|---:|---:|
| [tla:earlier_egyptian:1410/word/0](dev_gain.html#word-0) | Gain | 28550 | 709513 | 709513 |
| [tla:earlier_egyptian:3749/word/2](dev_loss.html#word-2) | Loss | 69300 | 69330 | 69300 |
| [tla:earlier_egyptian:3870/word/3](test_gain.html#word-3) | Gain | 138920 | 126990 | 126990 |
| [tla:late_egyptian:298/word/0](test_loss.html#word-0) | Loss | 77640 | 77700 | 77640 |

Run this command from the repository root to reproduce the first page.

```sh
python -m scripts.read_tla_dictionary --source models/tla_dictionary_reader/examples/dev_gain.png --output reading.json --html reading.html
```

Pictured sources and dictionary records derive from the Thesaurus Linguae Aegyptiae and the contributing academies under CC BY-SA 4.0. A German gloss belongs to its dictionary entry. [Source and license](../../../references/tla_dictionary_spelling_result.md) · [Native replay](replay.json)
