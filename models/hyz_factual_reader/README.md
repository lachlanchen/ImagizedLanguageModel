# Ask a fixed question about a pictured Huadong account

This reader takes an ordered oracle-bone sign strip and a question key. It uses the Heji visual sign model to obtain sign IDs, then scores the answer classes fitted for that question and view. It returns a coded answer, display wording, sign IDs and the SHA-256 of the supplied image. The production answer banks use all 95 aligned accounts on 52 pieces. Their training labels derive from an independent coding of Adam C. Schwartz’s English edition of the Huayuanzhuang East inscriptions. They support bounded factual questions. A historical interpretation of an entire inscription requires further evidence. [Factual reader protocol](../../references/hyz_pictured_facts_protocol.md)

Run from the repository root with the sign reader's Python dependencies and RapidFuzz installed. Both model directories must be present. The input uses the same 64 × 64 cells and view conventions as the sign reader. [Input format and sign reader](../oracle_account_reader/README.md)

```bash
python -m scripts.read_hyz_fact \
  --source models/hyz_factual_reader/examples/hd34_group0/rubbing.png \
  --view rubbing --question topic
```

The default question is `topic`. Other supported keys are `relation`, `divination_day`, `event_day`, `divination_time`, `event_time`, `polarity`, `weather`, `actor`, `patient`, `recipient` and `place`. Each bank uses the accounts with a coded answer for that field. Whether the source actually supports a question is a separate judgment.

## Full-fit example

Huadong HD34, group 0 (account 34.1), is the first aligned record in numerical piece and group order. It contributed to the production fit. The shipped reader answers the topic question with `ritual` in both original views. All twelve fields in each view were independently reconstructed from the all-account training rule. [Reconstruction and CLI receipt](../../references/evidence/oracle_reader_deployment/receipt.json)

| Source | Original strip | Production topic answer |
|---|---|---|
| Hand copy | [PNG](examples/hd34_group0/facsimile.png) | [JSON](examples/hd34_group0/facsimile.topic.json) |
| Rubbing | [PNG](examples/hd34_group0/rubbing.png) | [JSON](examples/hd34_group0/rubbing.topic.json) |

Out-of-piece evaluation fits a separate answer bank after excluding the test piece and the registered duplicate images. Use the piece-excluded replay for examples from that comparison. [Piece-excluded replay](../../scripts/replay_hyz_topic.py) · [Factual reading results](../../references/hyz_pictured_facts_result.md)

The pictured cells and sign addresses are from OBIMD, Key Laboratory of Oracle Bone Inscription Information Processing. The project records the source data under CC BY 4.0. The examples retain the prepared publisher-order strips. [Publisher dataset](https://huggingface.co/datasets/KLOBIP/OBIMD) · [Account alignment and edition](../../references/hyz_account_alignment_result.md)

## Optical-count topic companion

The optional order-free topic reader uses counts of independent optical sign choices. Its bank and receipt add **29,977 bytes** and its module and command add **1,999 bytes** alongside the shared reader code. It loads the shared Heji sign model. Both views of the full-fit HD34 example return `ritual` with this reader as well. [Hand-copy answer](examples/hd34_group0/facsimile.optical-topic.json) · [Rubbing answer](examples/hd34_group0/rubbing.optical-topic.json) · [Companion receipt](../../references/evidence/oracle_reader_deployment/optical_topic.json)

```bash
python -m scripts.read_hyz_topic --view facsimile \
  --source models/hyz_factual_reader/examples/hd34_group0/facsimile.png
```

## Deployment footprint and timing

The main factual bank and fit receipt add **1,379,687 bytes** to the sign model. The complete model files for `read_hyz_fact` total **4,103,791 bytes**, and its runnable Python source totals **12,394 bytes** including the shared sign reader. Its six directly imported distributions occupy 1,401,655,064 bytes here. Their installed required dependencies bring the total to 5,009,982,921 bytes across 34 distributions, including the CUDA libraries supplied with this PyTorch installation. Python and system libraries are outside the package count. The optical-count companion is itemized separately above.

For the 24 question/view combinations on HD34/0, median process-cold CLI time was **2.050 s**. Median warm in-memory time was **8.04 ms** per question over seven passes, including prediction of the sign IDs. The cold measurement includes interpreter startup, model restore, input I/O and JSON output, with normal filesystem caching. Both measurements used one CPU with GPU devices hidden. Independent all-account reconstruction of the TF-IDF ridge predictions matched every returned answer, with a maximum absolute class-score difference of $4.44\times10^{-16}$. [Files, independent checks and per-call timings](../../references/evidence/oracle_reader_deployment/receipt.json)
