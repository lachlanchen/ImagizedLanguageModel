# Printed derivative headword coverage

The three dictionaries supply original printed crops for 72 of the 699 development requests and 100 of the 811 test requests. The source ledgers retain all 1,510 requests in their original order. Multiple lexical analyses can share a headword and a crop. The first available book in the order Jin root, Jin affix, Ayto supplies the primary observation. [Source receipt](evidence/printed_derivative_heads/preparation.json)

| Coverage | DEV | TEST |
|---|---:|---:|
| Requests with an original crop | 72 | 100 |
| Distinct pictured heads / families | 72 / 62 | 97 / 77 |
| Requests with a Jin root / Jin affix / Ayto crop | 39 / 24 / 23 | 64 / 32 / 27 |
| Spellings outside optical training, requests / heads / families | 26 / 26 / 25 | 43 / 40 / 35 |
| Also outside the three historical scan tests, requests / heads / families | 13 / 13 / 12 | 19 / 17 / 15 |

The training replay recovered 8,717 real observations of 5,857 spellings and the seeded draw of 10,000 synthetic spellings. The selected original crop produced the exact normalized real training input for 45 DEV and 57 TEST requests. Six DEV and five TEST spellings occurred in synthetic training, including five per split that also occurred in real training. Zero primary crops matched normalized synthetic training ink. The earlier fresh Jin spelling test used 11 DEV and 21 TEST heads, the Ayto test used two and three, and the earlier 71-word Jin test used zero. The ledgers distinguish spelling, normalized pixels, and page reuse. Exposure outside these identified rosters remains unresolved. [DEV sources](evidence/printed_derivative_heads/dev.sources.jsonl.gz) · [TEST sources](evidence/printed_derivative_heads/test.sources.jsonl.gz)

Across both splits the Jin root index yielded 117 eligible locations, including 14 repeats, and seven ambiguous first lines. The affix index yielded 66 eligible locations, including ten repeats, and six ambiguous lines. Ayto yielded 47 distinct pictured heads. Its white Courier index and visible Helvetica-Bold heading share a horizontal origin. The locator correction checks both against the original entry. [Registration](printed_derivative_heads_protocol.md) · [Ayto locator](printed_derivative_heads_locator.md)

All 206 privately archived PNGs passed their digest checks. The first three distinct heads per book and split reproduced byte for byte from the addressed PDF pages. All 18 pictured spellings were legible and matched their indexed heads on visual inspection. Eight retained the original printed editorial stars. The 11,144 historical Jin word strips also reproduced in their original book order, and all 24 earlier Ayto test strips matched. The final one-core preparation took 58.47 seconds with 1.1 GiB reported peak memory and zero swap. The source audit measured availability and exposure. [Fixed pixel replay](evidence/printed_derivative_heads/replay.json)
