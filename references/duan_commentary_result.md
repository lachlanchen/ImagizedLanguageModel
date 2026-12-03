# Choosing the Shuowen clause that Duan explains

The frozen reader selected the edition's linked clause for **820 of 1,000 notes on 409 held headwords**. Equal weighting of headwords gave it a 12.44 percentage point advantage over lexical matching. The 95% paired interval was +9.62 to +15.25 points across 10,000 bootstrap samples of headwords. [Protocol](duan_pictured_commentary_protocol.md) · [Score and replay receipt](evidence/duan_commentary/score.json)

| Reader | Correct notes / 1,000 | Mean accuracy across headwords | Learned gains / losses against this reader |
|---|---:|---:|---:|
| Learned | 820 | 84.60% | — |
| Lexical matching | 696 | 72.16% | 207 / 83 |
| First pictured clause | 374 | 39.85% | 490 / 44 |
| Learned with exchanged note | 91 | 8.44% | 747 / 18 |

On 953 notes that omitted the full linked clause, the learned and lexical readers retrieved it 781 and 651 times, a headword-weighted advantage of 13.66 points. On the 47 literal notes, lexical matching led 45 to 39. Exchanging the query for the next note on the same page with a different linked clause reduced learned accuracy by 76.16 points across headwords. All three registered criteria passed. The exchange reused the donor note's previously frozen output. Every scored row gives the donor ID and answer hash. [Per-note ledger](evidence/duan_commentary/scores.jsonl.gz)

The first gain over lexical matching in release order was 祔. The learned reader quoted the linked clause **後死者合食於先祖。** and lexical matching returned 从示。付聲。. The first loss was 蒮. The reader returned 艸也。 and lexical matching recovered the linked quotation **詩曰。食鬱及蒮。**. On the two separately reserved 言 notes, both readers recovered both clauses, 直言曰言。論難曰語。 and 从口。䇂聲。. First-clause selection recovered one, and the exchange recovered neither. [Original pictures](evidence/duan_commentary/specimens.zip) · [Tile-checked readings](evidence/duan_commentary/specimen_readings.json)

The scorer verified 2,451 archived PNGs, replayed all 3,006 choices from the original three arms and checked 1,002 within-page exchanges. Eight separate CLI invocations reproduced the selected pixels. Grading measures exact quotation of a pictured candidate linked by the edition. It provides no independent human judgment of historical interpretation or free composition. Training and test share 87 distinct clause images, with disjoint headwords and pictured notes. The source is the shuowen.org transcription of Xu Shen's *Shuowen Jiezi* and Duan Yucai's 1815 *Shuowen Jiezi Zhu*. The historical texts are public domain and the digital data carry Apache-2.0. [Source and independent reconstruction](duan_commentary_preparation_result.md) · [Scorer](../scripts/score_duan_commentary.py)
