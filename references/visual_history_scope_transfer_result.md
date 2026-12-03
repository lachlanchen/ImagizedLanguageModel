# Following a change of scope across three historical pages

Two Chinese UMing requests both mention bronze and oracle-bone writing. One asks for the bronze form only. The other asks for every form, in chronological order, and the meaning. A previously trained shared-stage reader with optical matching elicited both exact replies to this pair on all three supplied pages, including one with a missing seal row. Its output on 言 carries the archived specimen B02975 in the first reply and all three specimens and the gloss in the second. [Request for one form](evidence/history_scope_transfer/uming-bronze-request.png) · [Actual reply](evidence/history_scope_transfer/uming-bronze-reply.png) · [Request for all forms](evidence/history_scope_transfer/uming-full-request.png) · [Actual full reply](evidence/history_scope_transfer/uming-full-reply.png)

| Typeface | Exact replies with normalized fragments / 36 | Exact replies with normalized shared reader / 36 | Complete pairs with normalized fragments / 6 | Complete pairs with normalized shared reader / 6 |
|---|---:|---:|---:|---:|
| English, native | 21 | 24 | 2 | 2 |
| English, Serif | 18 | 9 | 1 | 0 |
| English, Mono | 15 | 12 | 0 | 0 |
| Chinese, native | 15 | 24 | 0 | 2 |
| Chinese, UKai | 6 | 15 | 0 | 0 |
| Chinese, UMing | 18 | 27 | 0 | 3 |

A separate model-based author wrote twelve new requests in each language, six paired changes of scope. None exactly repeated an earlier named-example question. Each question was rendered in three faces and asked about three previously used pages. Each cell in the last two columns requires the writer to complete both instructions on all three pages with the expected ink and stop. All glyphs were available. The four readers had identical source pixels and writer weights. The raw and normalized receipts contain all four outputs for each of 216 page–question–face combinations. The inference archive records 30 different page/instruction executions and 100 unique PNGs. [Registered comparison](visual_history_scope_transfer_protocol.md) · [Request provenance](evidence/history_new_requests_v1/authorship.md) · [Full scores](evidence/history_scope_transfer/result.json) · [Original images](evidence/history_scope_transfer/images.zip)

The rule for promotion required a paired gain on both English Serif and Chinese UKai. Both missed that requirement. Even where a changed face yields many individual correct replies, reliably responding to *both* instructions remains harder. The scope result supports three specific pairs in Chinese UMing. Natural book layouts, other authors and general explanation remain open. [Page-specific grades and image identities](evidence/history_scope_transfer/scores.json)

## Replay both original answers

From the repository root, run the same frozen writer on the bundled page and each printed question. The final comparison checks every byte of each generated PNG. The first answer contains five glyph cells and the second contains 38.

```bash
workdir=$(mktemp -d)
examples=references/evidence/history_scope_transfer
for scope in bronze full; do
    python -m scripts.normalize_history_question "$examples/uming-$scope-request.png" "$workdir/$scope.png" || exit 1
    python -m scripts.write_character_history --page references/evidence/history_prompt_face/page.png --question "$workdir/$scope.png" --modifier-model models/shared_stage/shared-stage.npz --output "$workdir/$scope-reply" || exit 1
    cmp "$workdir/$scope-reply/answer.png" "$examples/uming-$scope-reply.png" || exit 1
done
```
