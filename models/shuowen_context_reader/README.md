# Reading a seal with a masked quotation

This reader accepts a photograph of a printed seal head and a typeset strip containing a historical quotation. One gray cell marks the omitted head. The reader assigns a probability to each candidate sequence of pictured glyphs and can emit its most probable definition opening as a PNG. Every opening ends in 也. [Model specification](../../references/shuowen_context_count_protocol.md) · [Source and quotation qualification](../../references/shuowen_usage_source_result.md)

The model fitted length and position counts on 5,626 Shuowen openings. Their bodies contained 10,286 positions and 2,967 distinct tile images. The optically estimated distribution over 474 radicals conditions the glyph counts. The quotation training set contained 345 families and 1,552 visible positions, with 584 distinct tiles. Of those tiles, 405 also occurred in a training definition body. All enrolled training inputs and targets rendered. [Fit receipt](fit.json)

```python
from pathlib import Path
from ilm.shuowen_context_reader import Model

model = Model.load()
state = model.features(Path("seal.jpg").read_bytes(),
                       Path("quotation.png").read_bytes(), "ordered")
answer = model.free(state)
Path("opening.png").write_bytes(answer["png"])
print(answer["gloss"], answer["stop"])
print(model.score_details(state, answer["body_keys"]))
```

The score is the total number of bits for the supplied body, including its length. Lower values indicate higher probability. Omit the final 也 when supplying `body_keys`. A raw tile is 1,024 row-major ink bytes, with 255 denoting black. Its lowercase SHA-256 also addresses it. A previously unseen concrete tile costs 8,202 bits. A missing tile image cannot supply a key. The most probable output can use one to four training body tiles in any combination, followed by the suffix. Longer nonempty bodies can be scored.

The `ordered` mode uses the visible glyphs and their positions on either side of the mask. The `bag` mode uses the same occurrences without their order. The `image` and `context` modes take their respective single input. For `exchanged`, supply the recipient photograph and donor quotation. The saved state contains the information needed to repeat scoring and free generation. The model shares the existing NumPy optical estimator and the native FIT glyph painter. The training receipt records the first FIT example, all five restored answers, and the hashes of those dependencies. [Runtime](../../ilm/shuowen_context_reader.py) · [Optical estimator](../seal_radical_eye/README.md) · [Native painter](../seal_gloss_ink/README.md)
