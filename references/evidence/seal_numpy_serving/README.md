# Serving Shuowen readings with NumPy

The NumPy reader returned the same six lexical fields as the frozen reader for **all 1,386 original seal crops** (679 DEV, 707 TEST). Agreement includes the headword, opening gloss, Xu entry ID, full entry text, gallery witness address and witness headword. Across the first 32 FIT crops the fixed optical descriptors matched exactly. The largest coordinate difference between the two learned 96-dimensional vectors was 1.34 × 10⁻⁷, the largest L2 difference was 3.67 × 10⁻⁷ and the minimum cosine was 0.999999999999934. The lexical agreement holds for the measured images. A change this small could still alter a closely tied witness on a new image. This exercise produced no new meaning grades. [Registration](../../seal_numpy_serving_protocol.md) · [Per-crop comparisons](comparison.jsonl.gz) · [FIT vectors](fit_vectors.json)

| One pinned CPU | NumPy, dense gallery search | Torch, bounded gallery search |
|---|---:|---:|
| Fresh process, one crop | **0.392 s** | 1.551 s |
| Fresh peak RSS, one crop | **71.5 MiB** | 624.5 MiB |
| Fresh process, 48 crops in order | **0.539 s** | 1.567 s |
| Fresh peak RSS, 48 crops | **71.9 MiB** | 625.4 MiB |
| Warm 48-crop panel, median of six passes | 0.241 s | **0.174 s** |

Fresh timings include imports, one restore, JPEG reads, 1 or 48 JSONL outputs, and process exit with the existing filesystem cache. The two backends produced byte-identical JSONL on both fresh calls. Each warm pass began with JPEG bytes in memory and ended with the six lexical fields. Each reader matched the frozen answers on all 288 of its timed calls. The faster warm Torch route uses a bounded selection kernel with dense fallback. The NumPy route scores every gallery row in float64. The measurements include both encoder and search. [Timing receipt](result.json) · [Individual warm timings](warm.json) · [Torch search method](../../../ilm/seal_lexical_lookup.py)

The readers share the same **11,395,731 bytes** of weights, gallery, dictionary and fit receipt. Including project code, the NumPy route uses 11,404,547 bytes. During its fresh lookup it loaded NumPy, Pillow, safetensors, cffi and defusedxml. Its imported distributions contained 87,177,492 bytes of installed files. The Torch route's imported distributions contained 1,255,763,827 bytes. The sizes of site-package files mapped into the process were 49,083,372 and 3,081,386,208 bytes respectively. These disk-size measures overlap and have different scopes from RSS. They exclude the Python interpreter and system libraries. The final accounting removes the verifier itself from the product file count and resolves the active distributions against their installed module paths. [Deployment footprint](receipt.json) · [Observed libraries](deployment.json)

Supply one or more cropped seal images in reading order. Each line on standard output is one lexical record. A blank crop or one with no eligible witness returns six null fields. The default backend uses NumPy. The flag `--backend torch` selects the existing Torch lexical lookup under the same batch interface. [CLI](../../../scripts/read_seal_batch.py) · [NumPy encoder](../../../ilm/seal_gloss_numpy.py)

```sh
python -m scripts.read_seal_batch first.jpg second.jpg > readings.jsonl
```

The original crops come from the CODH Tensho release of the 1873 Chen Changzhi edition of *Shuowen Jiezi*, held by Kyoto University. The reader also uses the EVOBC gallery and the archived Xu transcription. This release distributes code, hashes and measurements. The original model card lists the source licences and rights. [Source credits and model](../../../models/seal_gloss_reader/README.md) · [Reproducer](../../../scripts/verify_seal_numpy_serving.py)
