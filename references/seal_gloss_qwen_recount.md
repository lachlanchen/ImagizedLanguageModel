# Recount of 48 pictured Shuowen opening clauses

The learned open-gallery reader returned Xu Shen’s literal opening clause for 16 of 24 development crops and 13 of 24 test crops. Qwen3-VL 8B stopped normally on all 48 and returned zero exact openings. Each crop represents a distinct headword family. The results below use the same original seal JPEGs for every reader. [Matched result](evidence/seal_gloss_cost/result.json) · [Independent receipt](evidence/seal_gloss_qwen_recount/receipt.json)

| Exact opening | Development (24) | Test (24) |
|---|---:|---:|
| Learned reader, open gallery | 16 | 13 |
| Optical baseline, open gallery | 5 | 5 |
| Pixel baseline, open gallery | 1 | 0 |
| Learned reader, closed gallery | 0 | 0 |
| Qwen, picture alone | 0 | 0 |

The recount authenticated the native and Qwen releases before opening the references. For each case it compared the JPEG in the Qwen request and the native archive with the original CODH crop. It recovered the expected clause directly from the linked Xu transcription and checked each native quotation against its selected entry. All 48 archived UTF-8 answers agreed with their raw HTTP response. Exact byte comparison and the published rule allowing outer whitespace and one final 。 both gave zero Qwen matches. All 48 row identities, targets and per-arm decisions agreed with the original paired ledger. The edition link uses the catalogued head and its unique transcription. This recount did not reread the printed gloss on each page. [Source provenance and licences](shuowen_codh_source_protocol.md) · [Native release](evidence/shuowen_seal_gloss/freeze.json) · [Qwen release](evidence/seal_gloss_qwen/freeze.json)

Forty Qwen answers had the requested form of one to four Han characters followed by 也. On the test crop for 親, Qwen wrote `親，至也`, giving the headword and a comma before the exact target `至也`. Three answers were exact openings under another headword in the transcription. For example, Qwen returned `醉也` for 𨢡, whose entry opens `擣榆𨡓也`. The entry for 醺 does open `醉也`. These observations describe the wording. Semantic equivalence was ungraded. [Per-case readings and entry addresses](evidence/seal_gloss_qwen_recount/cases.jsonl.gz)

Reproduce the recount from the checkout with `python -m scripts.recount_seal_gloss_qwen`. It reads archived model responses and needs only CPU. [Recount code](../scripts/recount_seal_gloss_qwen.py)
