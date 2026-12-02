# Pictured requests about word origins and historical writing

Two PNGs supply the question and a structured dictionary page. Each horizontal cell is 32 pixels square. A learned question reader chooses one of seven operations. A recurrent origin writer can consult up to four evidence rows. A separate Chinese clause writer cites a selected historical specimen. The historical page uses the provided printed stage keys. Values pass through as original pixels. Both writers run locally. The model often misreads which field a rephrased instruction requests.

```sh
python -m scripts.write_scope_field \
  --page models/scope_field/examples/historical/pass/page.png \
  --question models/scope_field/examples/historical/pass/question-0.png \
  --output /tmp/ilm-historical.png
```

The paired question in the same directory requests the bronze form. The first failed English pair is in `historical/miss`. The 言 application in `examples/yan` includes three separately requested specimens. Its fourth request asks for a complete history and produced an empty output. [Measurements and limitations](../../references/scope_field_result.md)
