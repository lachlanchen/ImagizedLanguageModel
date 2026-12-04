# Predicting a Shuowen radical from a seal crop

Supply a cropped glyph image to obtain probabilities for 474 attested Xu radical headings and up to 32 neighbouring FIT images. The nearest image is the first training witness in the returned list. The estimator uses the strokes in the image, including their position in the left, right, top and bottom halves. Its output is an estimate of the editorial radical. A downstream writer can use that estimate as evidence when predicting a gloss. [Algorithm and calibration rule](../../references/seal_radical_eye_protocol.md)

```python
from pathlib import Path
from ilm.seal_radical_posterior import Eye

eye = Eye.load("models/seal_radical_eye")
result = eye.predict(Path("crop.jpg").read_bytes())
most_likely = max(result["radicals"], key=result["radicals"].get)
print(most_likely, result["radicals"][most_likely], result["nearest_id"])
```

Each entry in `neighbors` has an original FIT source `id`, a visual `similarity` and a normalized `weight`. Identical canonical images are excluded before ranking. A blank crop returns the learned radical prior, an empty neighbour list and a null `nearest_id`. Every represented heading receives positive probability. [Runtime](../../ilm/seal_radical_posterior.py)

### FIT and calibration

The final model uses all 5,626 licensed CODH crops across 5,625 FIT families, including 132 radicals observed once. It combines a ridge classifier on 1,068 image features with a distribution over the radical labels of optically similar FIT crops. At deployment it restores the shared 461,520-byte convolutional encoder, which previously learned from FIT head images and historical atlas counterparts. It uses only the new FIT witness bank for retrieval. The estimator's own classifier, geometry and fit receipt total 4,222,713 bytes. The CPU fit took 13.45 seconds with peak process RSS of 276.0 MiB and swap disabled. [Fit receipt](fit.json) · [Shared encoder, gallery history and source licences](../seal_gloss_reader/README.md)

For calibration, 4,516 rows supplied the ridge coefficients and witness bank. The other 1,110 rows belonged to different families. Forty of their true radical labels were absent from the inner fit and counted as misses in the ranks. With equal classifier and neighbour weights and a classifier temperature of 1/16, the correct radical appeared first on **589/1,110** rows and in the first five on **791/1,110**. Mean target loss on the 1,070 supported rows was **2.494 nats**, compared with 2.873 for the best classifier-only temperature, 3.469 for the neighbour distribution, and 4.817 for the empirical prior. The mixing parameters were selected on these same rows, and the upstream encoder had already seen the FIT cohort. These figures describe internal calibration. [Full calibration grid](fit.json)

An independent pass restored the assets and recomputed every FIT image address, optical descriptor and attached radical. On the first 32 FIT crops it reproduced all 1,024 selected neighbour addresses in order, including each source exclusion. The largest absolute difference among the independently recomputed radical probabilities was below 6.39 × 10⁻¹⁶. The restored ridge coefficients satisfied the full-data normal equations with a maximum absolute residual of 2.63 × 10⁻¹⁴. [Audit receipt](../../references/evidence/seal_radical_eye/audit.json) · [Reproducer](../../scripts/audit_seal_radical_eye.py)
