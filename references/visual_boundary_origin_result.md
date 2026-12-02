# Asking the visual writer for a two-sentence word origin

The passage reader preserved the naming relation on 22 of 24 unfamiliar English dictionary pages. Passing its output ink to the trained whole-sentence editor preserved 18. None of the 24 edited answers conveyed the reason in two independently grammatical sentences. The study missed its prospective requirement of six complete answers and a strict gain over both controls. [Registered test](visual_boundary_origin_transfer_protocol.md) · [Complete paired results](evidence/visual_boundary_origins/assessment.json)

| From the same pictured question and entry | Attested reason, participants and qualifications | Two grammatical sentences | Both |
|---|---:|---:|---:|
| Original passage reader | 22/24 | 0/24 | 0/24 |
| Reader plus local editor | 15/24 | 0/24 | 0/24 |
| Reader plus whole-sentence editor | 18/24 | 0/24 | 0/24 |

For **Huevos**, the reader returned the explanation about collecting iguana and bird eggs on the island. Both editorial arms inserted a claim about being a free agent. For **Honduras**, the learned writer retained the possible attribution to Columbus but ended a clause with “come from .”. For **Barrow**, even the reader omitted the relationship between the town and the point whose name it shares. These are different failures of source selection, factual preservation and grammar. The conservative reader remains the more reliable option for returning the source's explanation on this panel. [All masked readings](evidence/visual_boundary_origins/masked_reviews.json) · [All original PNGs](../publication/ilm-nature/evidence/visual_boundary_origins.zip)

The frozen source roster comes from 384,181 public English etymology records. We used paragraphs of 15–80 words with explicit naming cues. After renderability, overlap and headword checks, 2,101 distinct eligible headwords remained. We took the first 48 in salted hash order. Previously studied reason entries and exact normalized WikiSplit fitting sources were excluded. The same canonical question image was used on every aligned page. The request for two sentences selected the editing mode through the program interface. Neither the headword exclusion nor the page format establishes robustness to arbitrary scans, freely worded questions or all dictionary genres. [Release, licensing and roster](evidence/visual_boundary_origins/sources.json)

The two editors each chose a split on 46 of 48 passages. There were 144 final output PNGs, 48 intermediate reader replies and 49 input PNGs including the shared question. Each text readback reproduced the original answer PNG. Two model-based collaborators who helped implement the studies assessed disjoint halves under concealed arm labels, covering 56 unique replies on the first 24 pages. They could see the question, source and answer. This is a single small panel with no independent human adjudication. All three arms earned zero on the complete-answer endpoint. [Emission receipts](evidence/visual_boundary_origins/emissions.json) · [Evaluations and paired counts](evidence/visual_boundary_origins/assessment.json)

To replay the first held answer, unpack the archive from the repository root and run the released model. By default, the program returns the grounded passage selected by the reader. The example below explicitly invokes the trained two-sentence editor. Use `--writer literal` to replay the local edit.

```sh
unzip -d /tmp/ilm-origins publication/ilm-nature/evidence/visual_boundary_origins.zip
python3 -m scripts.explain_pictured_origin --page /tmp/ilm-origins/origin/000/page.png \
    --question /tmp/ilm-origins/question.png --writer learned --output /tmp/ilm-origins/replay.png
cmp /tmp/ilm-origins/replay.png /tmp/ilm-origins/origin/000/learned.png
```

The screenshot-sized input pages contain aligned 32-pixel glyph cells. At inference the reader uses one trained question and chooses contiguous word images. The editor sees those pixels and writes a new PNG using its learned operations. There is no external LLM in that path. Source text and its visual reproductions are attributed to Wiktionary contributors through Wiktextract and Kaikki under CC BY-SA 4.0. [Dataset card](../datasets/ilm_etym/README.md) · [Edit-bank training and Wikipedia attribution](visual_clause_boundary_result.md)
