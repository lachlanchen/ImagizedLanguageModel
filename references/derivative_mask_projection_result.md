# Projecting the word vocabulary only where a mask is scored

The definition writer completed a training forward and backward pass in a median **31.48 ms** with the reduced projection, compared with **38.32 ms** for the original implementation on one CPU core. The comparison used the first eight eligible training requests, the complete bank of 15,374 word and stop classes, and the same dropout draws. The reduced path was faster in all six paired measurements. It sends 41 supervised decoder states to the generator. The dense path sends all 112 positions in the padded batch. All positions still participate in bidirectional attention. [Protocol](derivative_mask_projection_protocol.md) · [Original timings and input IDs](evidence/derivative_mask_projection/result.json)

| Measurement on the same batch | Dense projection | Supervised positions |
|---|---:|---:|
| Combined word and length loss | 10.42992783 | 10.42992687 |
| Generator logit storage | 6,887,552 bytes | 2,521,336 bytes |
| Peak resident memory in a fresh process | 585.69 MiB | 583.05 MiB |

The two paths assigned identical float32 probabilities to every scored target. The largest absolute gradient difference across all 74 trainable parameter tensors was (1.12\times10^{-8}). In float64, the smaller fixture agreed to (2.78\times10^{-17}). Selecting states after attention retains the influence of the visible words on every supervised word. Identically printed source occurrences continue to share probability with the generator. The new training path passed the registered numerical and timing conditions. [Implementation](../ilm/derivative_mask_writer.py) · [Gradient and stopping checks](../tests/test_derivative_mask_writer.py)

Across the registered 40 training sweeps the dense path would process 8,333,835 padded target slots. Of these, 2,789,902 contain real words or stops. The expected number supervised by the random mask is 1,910,603, or 22.93% of the dense projections. The training receipt records the realized count for each sweep. The timing above covers one CPU batch through backpropagation. Full GPU training time, physical board energy and held-out writing quality require the scheduled run and separate judgments. [Schedule calculation](../scripts/audit_derivative_projection.py) · [Training program](../scripts/train_derivative_mask_writer.py)
