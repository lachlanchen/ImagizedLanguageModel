# English translation target cache

The fixed translation plan maps all 60,652 Tatoeba and Kaikki TRAIN links to 45,526 distinct English strings. Equal UTF-8 strings share an index. Each row retains its original corpus ID. The key at each index is the SHA-256 of the cleaned English text. A complete array of L2-normalized, little-endian float32 vectors would require 186,474,496 payload bytes (177.84 MiB) in 178 shards of up to 256 strings. The published material contains the plan and row mapping. Bulk encoding has not run. [Plan manifest](manifest.json) · [Original row to vector index](rows.jsonl.gz) · [Ordered string hashes](keys.txt)

The preparer reads only the pinned Tatoeba and Kaikki TRAIN labels, the public bilingual locator file, and their aggregate release metadata. It uses the original English wording with whitespace and NFC normalization. Machine-translated PAWS-X examples are excluded. Preparation can be repeated without loading the teacher.

```sh
python -m scripts.etym.cache_bilingual_sentence_targets prepare
```

The default directory is `artifacts/bilingual_sentence_targets`. The expected SHA-256 of `translation/plan/manifest.json` is `250be92adbcc9c12160c7fd5450a890e34a1efd30086a4e633a0d1ebe4265773`. Under a separately assigned GPU and time allowance the encoder invocation takes the following form. The process inherits the assigned physical GPU in `CUDA_VISIBLE_DEVICES`. On CPU use `--device cpu`.

```sh
python -m scripts.etym.cache_bilingual_sentence_targets encode \
  --plan-sha256 250be92adbcc9c12160c7fd5450a890e34a1efd30086a4e633a0d1ebe4265773 \
  --device cuda --threads 2 --batch 16 --max-seconds 900
python -m scripts.etym.cache_bilingual_sentence_targets verify
```

The worker verifies the existing local BGE-M3 model, license, SHA-256 of the executable, source hashes, row mapping and numerical settings. A single dedicated local llama.cpp process serves the invocation. The worker checks each response index, dimensionality and finiteness, L2-normalizes in float64, stores float32, and atomically publishes each complete shard with its digest. After interruption, repeat the same invocation to verify completed shards and resume at the first missing one. A changed configuration or damaged shard fails validation. An exclusive lock prevents concurrent writers. The completed receipt addresses all shard receipts. The reader `Targets(root, expected_sha256=terminal_hash)[original_id]` returns a memory-mapped vector.

A separate optional `prepare --kind gloss` indexes Kaikki's original TRAIN definitions, independent of translation availability. Glosses equal to an indexed translation reuse its existing vector. Other glosses get separate indices. Encoding this table requires its own plan SHA and `--base-sha256` equal to the verified terminal translation cache SHA, with the same embedding configuration. No optional gloss bank was requested for the production run or encoded here. [Cache implementation](../../../../scripts/etym/cache_bilingual_sentence_targets.py) · [Interruption, corruption and row-lookup tests](../../../../tests/test_bilingual_sentence_targets.py)

The detached teacher supplies training targets only. Direct Chinese-usage-to-definition guidance missed its registered criterion on the training probe. Future independent evaluation must screen both languages for overlap. [Teacher qualification and exposure limits](../../../bilingual_sentence_supervision_result.md)
