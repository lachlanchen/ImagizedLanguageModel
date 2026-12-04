# Serve a pictured definition on GPU0

The optional GPU entry point restores the released four-pass masked writer. It reads a primary-font PNG with four optical rows giving the derivative, base, affix and base sense. It writes the complete answer PNG together with the predicted length, EOS status and four commitment stages. The default checkpoint is `models/derivative_mask_writer/`. [Source format and typed input](define-derivative.md)

```sh
scripts/with_ilm_gpu python -m scripts.write_gpu_derivative \
  --source request.png --output definition.png --trace definition.json
```

The Python environment needs NumPy, Pillow, safetensors and CUDA-enabled PyTorch. Use `--model DIR` for an alternate local copy of the same released checkpoint. `--device cpu` exercises this entry point on a CPU.

The serving study measures a fresh process on the same 48 pictured requests previously sent to Qwen. Its ledger records the source and answer image addresses, stop, trace, latency, and exact agreement with the published CPU answer. Each model serves one request at a time. The Qwen measurement includes its local HTTP service. The native measurement includes interpreter startup, model restore, PNG decoding, inference, answer encoding and shutdown. Both energy readings cover the whole board during their respective service intervals. [Registered measurement](../references/derivative_gpu_serving_protocol.md)
