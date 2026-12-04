# English translation vectors for visual supervision

Every one of the **60,652 licensed TRAIN links** resolves to the BGE-M3 vector of its English translation. The fixed plan includes 31,330 Tatoeba links and 29,322 English Wiktionary links via Kaikki. Deduplicating exact normalized English strings gives **45,526 vectors**. The same string can serve several Chinese examples. The CPU readback checked all 60,652 original IDs against the published row map and found zero mismatches. [Row map and string hashes](evidence/bilingual_sentence_supervision/cache_plan/manifest.json) · [Lookup replay](evidence/bilingual_sentence_supervision/cache_result/lookup_replay.json) · [Corpus attribution and selection](bilingual_sentence_supervision_result.md)

## Numerical verification

The first eight inputs were fixed by the plan’s original index order. Each backend received the same eight English strings, without a prompt, using the same BGE-M3 GGUF and CLS pooling. Each comparison used all 1,024 coordinates after normalization and float32 storage. The printed extremes summarize eight individual comparisons. [Input hashes, per-vector norms and digests](evidence/bilingual_sentence_supervision/cache_result/verification.json) · [Encoder binding](evidence/bilingual_sentence_supervision/cache_result/binding.json)

| First-eight check | Acceptance limit | CPU vs. GPU0 |
|---|---:|---:|
| Lowest cosine | ≥ 0.999 | 0.9999996232 |
| Largest absolute coordinate difference | ≤ 0.015 | 0.00010375 |
| Largest per-vector RMS difference | ≤ 0.002 | 0.00002713 |

All eight GPU preflight vectors were byte-identical to their final cache entries after production batching. Because the plan orders inputs by length, these eight strings cover only its short-input end. Across the **full cache**, the 45,526 float64-recounted L2 norms ranged from **0.9999999700 to 1.0000000300**. The server recorded 45,526 completions of 3–57 tokens, all untruncated. One invocation took 157.9 seconds including preflight and verification, with two pinned CPU cores, 2.50 GiB peak cgroup memory, zero swap and a sampled 1,146 MiB peak GPU allocation. GPU0 handled the entire production run without fallback. [Full verification](evidence/bilingual_sentence_supervision/cache_result/verification.json) · [Backend completion recount](evidence/bilingual_sentence_supervision/cache_result/lookup_replay.json)

## Loading and replay

The private cache lives at `artifacts/bilingual_sentence_targets/translation/`. It contains 178 shards of little-endian float32 vectors, indexed from 0 to 45,525, with 186,474,496 bytes of vector payload. The public receipt authenticates every shard. The private `vector_index.jsonl.gz` records the index, English string hash, vector payload hash and norm of each row. Its digest is in the lookup receipt. [Terminal receipt](evidence/bilingual_sentence_supervision/cache_result/complete.json) · [Lookup receipt](evidence/bilingual_sentence_supervision/cache_result/lookup_replay.json)

```python
from pathlib import Path
from scripts.etym.cache_bilingual_sentence_targets import Targets

targets = Targets(
    Path("artifacts/bilingual_sentence_targets"),
    expected_sha256="8caa533ad8d76f48749162df4f38aa7c94955f8b3133367920169cfed3bf3123",
)
# row_id is an original bilingual TRAIN row ID in the published mapping.
vector = targets[row_id]
```

Use the following commands to verify the existing shards and reproduce the index and CPU lookup receipt.

```sh
python -m scripts.etym.cache_bilingual_sentence_targets verify
OPENBLAS_NUM_THREADS=1 python -m scripts.etym.recount_bilingual_translation_targets
```

To reproduce the production run on a workstation with the pinned source holdings, model and server, prepare the registered translation plan first. The owner acquires the GPU0 lock and visual priority marker. This invocation uses the original limits, including a 15-minute runtime cap. Completed shards have individual receipts and survive interruption. [Preparation](evidence/bilingual_sentence_supervision/cache_plan/README.md) · [Run and parity checks](../scripts/etym/run_bilingual_translation_cache.py) · [CPU lookup recount](../scripts/etym/recount_bilingual_translation_targets.py)

```sh
systemd-run --user --unit=ilm-bge-translation-cache --collect \
  -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p RuntimeMaxSec=900 \
  -p WorkingDirectory="$PWD" --setenv=CUDA_VISIBLE_DEVICES=0 \
  --setenv=OMP_NUM_THREADS=2 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=MKL_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
  /usr/bin/taskset -c 4,5 "$(command -v python3)" -um scripts.etym.run_bilingual_translation_cache
```

The cache supplies privileged English translation targets for training. The earlier TRAIN probe recovered both same-head definitions for 48/64 heads given the English translations and 29/64 given the Chinese usages, below the direct Chinese sense-guidance threshold of 40. Student learning, held generalization and the teacher’s pretraining overlap remain unmeasured by this cache. [TRAIN teacher qualification](bilingual_sentence_supervision_result.md)
