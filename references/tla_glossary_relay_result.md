# Translation from the Egyptian reader’s German cues alone

Removing the image attachment reduced Qwen’s prompt processing from **3.844 to 0.598 seconds** across the same 32 sources. The CPU reader still received each original Egyptian PNG. Only its ordered list of German dictionary wordings reached Qwen. All 32 relay requests returned text, with 31 natural stops and one 128-token cap. The pictured contextual condition also had 31 natural stops and one cap. Translation fidelity has its own masked assessment. [Registered intervention](tla_glossary_relay_protocol.md) · [Supplemental assessment design](tla_cue_only_assessment_protocol.md)

| Sum over the 32 matched requests | Image and contextual cues | Contextual cues alone |
| --- | ---: | ---: |
| Transmitted request bytes | 257,648 | 23,516 |
| Prompt tokens reported by Ollama | 41,218 | 5,713 |
| Generated tokens | 910 | 680 |
| Prompt evaluation, seconds | 3.844 | 0.598 |
| Generation, seconds | 6.558 | 4.777 |
| Model load, seconds | 8.031 | 7.591 |
| Total model-reported time, seconds | 19.613 | 13.346 |
| Client HTTP wall time, seconds | 19.660 | 13.393 |

Every row has both measurements. The first contextual request also opened each service and contributed 3.471 and 3.172 seconds of reported load time, respectively. The original contextual requests were interleaved with three other conditions. The relay ran consecutively in a separate service. Its shorter replies contributed to its shorter generation time. The measurements do not isolate a speedup at equal translation quality. [Paired costs, denominators and service receipts](evidence/tla_glossary_relay/cost.json)

The final model residency was **10,210,393,456 GPU bytes in both services**. At the last service observation the relay had run for 21.61 seconds and recorded a peak host cgroup allocation of 1,725,681,664 bytes. The four-condition pictured service recorded 15,032,385,536 bytes across 128 requests. Both used zero swap. Restoring the CPU reader took 0.463 seconds on the relay run, and predicting cues and constructing both request variants took another 0.098 seconds across the 32 images. The relay service consumed 23.85 CPU seconds through exit, including archive verification. [Joint relay receipt](evidence/tla_glossary_relay/freeze.json) · [Original four-condition release](tla_glossary_writer_result.md)

The common German instruction asks Qwen to translate the pictured sentence and check its dictionary cues against the image. Every relay request retains those words after the image is removed. A reading of all 32 returned strings found **zero explicit mentions of a missing image and zero requests to supply one**. The capped response restated numbered dictionary entries until the token limit. These observations describe the handling of the prompt. [Exact original request and response bytes](evidence/tla_glossary_relay/raw.zip) · [Development answers](evidence/tla_glossary_relay/emissions.json) · [Test answers](evidence/tla_glossary_relay/test_emissions.json)

## Reproduce the relay

The CLI restores the frozen CPU reader from the original PNG and constructs the same text-only Qwen request used in the comparison. Use `--plan-only` to inspect the projected cues and request bytes without running Qwen. [Public CLI](../scripts/write_tla_cue_relay.py) · [Signed roster and request hashes](evidence/tla_glossary_relay/plan.json)

```sh
CUDA_VISIBLE_DEVICES=0 python -m scripts.write_tla_cue_relay translate \
    --source egyptian.png --out-dir relay-output
```

CPU verification recomputes all contextual cues, compares each reconstructed full request to the original transmitted request, removes its user image field, and verifies the exact relay request, returned UTF-8, PNG and paired costs. The original source PNGs remain available alongside the answers for review. [Development PNGs](evidence/tla_glossary_relay/pixels.zip) · [Test PNGs](evidence/tla_glossary_relay/test_pixels.zip)

```sh
python -m scripts.write_tla_cue_relay verify \
    --plan-sha256 471074c19c386b37b085995cd7988ac72e34e630f183f6c238f7a115956cb9ef
```
