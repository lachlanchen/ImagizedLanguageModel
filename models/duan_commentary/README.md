# A visual reader for Duan Yucai’s Shuowen commentary

Which part of a dictionary entry does a particular note explain? This reader compares a pictured Chinese note with each pictured clause of the same entry and returns the selected clause as ink. On **1,000 notes from 409 held-out headwords** it recovered **820** links recorded in the edition. Choosing by glyph overlap recovered **696**. Giving the trained reader a different note from the same entry reduced agreement with the original link to **91**. [Scores and original examples](../../references/evidence/duan_commentary/score.json)

### Try 言

The entry includes the clause “从口。䇂聲。” The short note “語軒切。十四部。” gives pronunciation information. Running the following command from the repository root produces the reader's actual selection for that note. The headword selects the page in the digital edition. The model receives the note and the candidate clauses as pixels.

```sh
python3 -m scripts.read_shuowen_note --headword 言 \
  --text '語軒切。十四部。' --output /tmp/shuowen-answer.png
cmp /tmp/shuowen-answer.png models/duan_commentary/examples/yan-2/reply.png
```

For the longer first note, use `--note-number 1` in place of `--text`. It returns “直言曰言。論難曰語。” Both notes were reserved as demonstrations because 言 had been examined earlier. The lexical control also selected both correctly. [Original page](examples/yan-2/page.png) · [Short note](examples/yan-2/note.png) · [Returned clause](examples/yan-2/reply.png)

The following interface accepts two native PNGs directly and requires the weights, page and note. The page contains clauses on a 32-pixel glyph grid, with grey dividers; the note uses the same glyph grid. This path uses neither an installed font nor a text dictionary.

```sh
python3 -m scripts.write_duan_commentary \
  --page models/duan_commentary/examples/yan-1/page.png \
  --note models/duan_commentary/examples/yan-1/note.png \
  --output /tmp/quoted-clause.png
```

### Evidence and limits

Each answer is a quotation of a supplied clause. The learned decision is which clause the note explains. Across headwords given equal weight, the reader improved over lexical overlap by **12.44 percentage points** (paired 95% bootstrap interval **9.62–15.25**). On 953 notes that did not contain the complete answer verbatim, it recovered 781 links versus 651 for overlap. On the 47 literal notes, it recovered 39 versus 45. The benchmark tests the alignments of this particular edition in one modern typeface. Recurring classical phrases can cross headword splits. Historical-image recognition, unsupplied commentary and new etymological claims require separate evidence. [Registration](../../references/duan_pictured_commentary_protocol.md) · [Source and font coverage](../../references/evidence/duan_commentary/preparation.json) · [First gain, first loss and both 言 examples](../../references/evidence/duan_commentary/specimens.zip)

The model represents single glyph images and adjacent glyph pairs by signed hashes. Two 48-dimensional projections learn associations between the note and the lemmata; two additional weights score direct visual overlap. All 786,434 parameters were trained from scratch in six passes over 9,710 notes. The recorded fit took 7.07 seconds on one CPU core, after preparing the training features. At inference the selected pixels are copied directly from the page, including rare forms. [Fit receipt](fit.json) · [Program and training objective](../../ilm/visual_lm/duan_reader.py)

Xu Shen's text and Duan Yucai's historical commentary are public domain. The digital commentary data come from the CJKVI dictionary database, distributed under Apache-2.0. The renderings use Noto Sans CJK TC. [Corpus attribution](../../datasets/ilm_etym/README.md)
