# Setting B data and held-text roster

**Pass, 3 December 2026.** The full-source hash split produced 339,389,076 training tokens from 1,257,498 of the 1,270,238 MiniMind lines. The other 12,740 lines contain 3,414,036 tokens in hash order. The first 65,536 tokens form development and the next 65,536 form test. They decode to 96,060 and 90,855 characters, respectively. An independent pass over the source verified the SHA-256, the membership and order of every roster line, and the token intervals. The registered roster script re-encoded the held lines and exactly reproduced both scoring arrays. B's first 50,000,000 training tokens match the sealed A array byte for byte. [Machine receipt, payload and file hashes](setting_b_data.json)

## Exposure at the cuts

All source line numbers and roster ranks below are zero-based. The development/test boundary falls inside line **638247**, rank **263**. Development contains its first **802** tokens and test its remaining **1,410**. This is the sole text identity shared between the two scoring intervals. Test ends after **63** tokens of line **10206**, rank **522**, leaving 326 tokens of that same exposed line outside scoring. The untouched roster starts at rank 523.

| Held status | Lines | Distinct text hashes |
| --- | ---: | ---: |
| Contributed tokens to B development or test | 523 | 523 |
| Entirely after B's test interval | 12,217 | 12,216 |
| Identity present on both sides of B's exposure boundary | 0 | 0 |
| B-untouched with an identity in A's development or test interval | 729 | 729 |
| B-untouched with an identity outside both A and B scoring intervals | 11,488 | 11,487 |

The only repeated held text has SHA-256 `6de49f2cbb6ba73aedf90940a3a8ba1ac8db2acbdc3904683de038180ead6f9f`. It occupies source lines 1192776 and 1214910, roster ranks 5519 and 5520. Both occurrences are 289 tokens long and are untouched in B. A's exposure was reconstructed by restricting the full roster to source lines before A's verified boundary and recounting its two scoring intervals. These exposure counts refer to the registered like-text splits.

## Files and execution

The private data directory is `artifacts/e66b_like_text/B/`. It contains `train_tokens.npy`, `dev_tokens.npy`, `test_tokens.npy`, `manifest.json`, the per-line `roster.jsonl` and its summary `roster.json`. The roster SHA-256 is `d31cc46673614e800b91729951d3299680a2a4c06571522ddd2dbb754090e28e`. The authenticated source and tokenizer were reused through `artifacts/e66_workstation/source.jsonl` and `artifacts/e66_workstation/tok/`. E66's active original-split process used `artifacts/e66_full_corpus/`, its own lock and its original contiguous-tail split with 342,118,730 training tokens.

The preparation session `ilm-e79-b-data:0.0` (PID 2826587) waited for the 48 GiB visual reservation plus 5 GiB of preparation headroom. The registered tokenizer (PID 2850455) ran on CPU 11 in 338.78 seconds with peak RSS of 4.38 GiB. The serial roster pass (PID 2912703) took 10.70 seconds. Publication verified all six files, released the data lock and exited 0 at 08:57:22 HKT. The private runtime log is `artifacts/e66b_like_text/B/preparation.log`. The run consisted solely of data preparation and verification. [Preparation script](prepare_b.sh) · [Verifier](verify_b.py)
