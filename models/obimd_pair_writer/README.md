# Restoring adjacent signs on a pictured oracle-bone inscription

Given a line of OBIMD facsimile hand copies with two consecutive signs erased, the writer predicts an ordered pair of edition sign IDs. It draws each predicted ID using its first available training exemplar. These are predictions of the annotated sign identities. The pictured strokes belong to the exemplars; the missing signs' original strokes and pronunciations cannot be reconstructed from these predictions alone. [Training protocol](../../references/obimd_pair_writer_protocol.md) · [Source and crop conventions](../../references/obimd_gap_data_protocol.md)

## Held-out restoration

The learned writer recovered both erased edition labels on **76 of 803 development groups and 50 of 679 test groups**. The optical count control recovered 103 and 51, respectively. Neither split met the registered requirement for a positive lower confidence bound against both optical counts and exchanged context. [Development results](../../references/evidence/obimd_sign_pair_assessment/dev.result.json) · [Test results](../../references/evidence/obimd_sign_pair_assessment/test.result.json)

| Exact ordered pair | Development | Test |
| --- | ---: | ---: |
| Learned joint winner | 76/803 | 50/679 |
| Optical count control | 103/803 | 51/679 |
| Position and frequency control | 54/803 | 36/679 |
| Learned, on groups with a matched donor | 76/763 | 49/654 |
| Exchanged context, on the same groups | 51/763 | 37/654 |

Giving each inscription piece equal weight, the learned writer's advantage over optical counts was −3.41 percentage points on development (95% interval −6.02 to −0.86) and −0.21 on test (−2.75 to +2.27). Its advantage over exchanged context was +2.29 points on development (+0.51 to +4.15) and +1.95 on test (−0.09 to +3.99). The original images show the first gain and loss against optical counts in release order for each split. [Development specimens](../../references/evidence/obimd_sign_pair_assessment/dev.specimens.zip) · [Test specimens](../../references/evidence/obimd_sign_pair_assessment/test.specimens.zip)

Across individual signs in the drawn pairs, the learned writer recovered 361/1,606 development signs and 261/1,358 test signs. Optical counts recovered 343 and 214, respectively. [Independent assessment](../../references/obimd_sign_pair_assessment_result.md) · [Recount from original inscription addresses](../../references/evidence/obimd_sign_pair_assessment/recount.json)

Choosing the most probable ordered pair from the learned distribution recovered more pairs than combining its two marginal winners. The joint decision gained 32 pairs and lost one on development (76 exact versus 45), and gained 16 and lost one on test (50 versus 35). Although the writer can emit any pair of addressed sign IDs, it recovered zero exact pairs among the 150 development and 130 test groups whose target pair never appeared in training. [Assessment protocol](../../references/obimd_sign_pair_assessment_protocol.md)

## CPU inference

Supply a grayscale PNG 64 pixels high with one 64 × 64 cell per original position. Visible crops contain black ink on white. Preserve missing cells as solid white and paint the two adjacent erased positions solid gray (127). Pass the zero-based position of the first erased cell. The command below replays the first training example. [Command](../../scripts/write_obimd_pair.py) · [Training example](fit_replay/source.png) · [Fit receipt](fit.json)

```sh
python -m scripts.write_obimd_pair --source models/obimd_pair_writer/fit_replay/source.png --mask 8 \
    --mode learned --output pair.png --trace pair.json
```

The output PNG is 128 × 64. The trace gives its two sign labels, the five highest-probability ordered pairs and the five highest-probability labels at each position, with natural-log probabilities. Each position's ranking sums the joint probabilities over all possibilities at the other position. The two single-position winners can therefore differ from the pair in the PNG. Ties favor the lower class index, assigned by sorting the UTF-8 bytes of the native edition labels. [Model and decoding code](../../ilm/visual_lm/obimd_pair_writer.py) · [Joint and marginal decision rules](../../references/erased_sign_pair_decision.md)

The learned model reads at most 16 positions on either side. It combines a convolutional reader with a bidirectional Transformer. The two mask positions predict a first-sign distribution and a second-sign distribution conditioned on the first sign. Inference evaluates every pair of training labels, including unobserved pairs. The `optical_count` mode reads the surrounding images with the same convolutional classifier and combines smoothed forward and reverse context counts. The `position_frequency` mode uses pair frequency and relative gap position. The three modes draw from the same exemplar inventory. The labels need not have an agreed modern reading.

## Training and replay

The model has 696,589 trainable parameters and 1,327 native sign labels, giving 1,760,929 possible ordered outputs. Eight complete sweeps through 5,733 training groups supplied 45,864 masked-pair presentations and 263,672 visible-sign classification targets in 1,440 optimizer updates. The cyclic mask schedule visited 24,267 of 25,756 eligible group-and-gap positions. A recount from the original training sequences reproduced every group order, mask and visible-sign count. All 45 optimizer states reached the terminal update and every deployed tensor matched its checkpoint. [Fit and bound files](fit.json) · [Execution and exposure checks](execution.json)

On the RTX 4090 D, the service took 29.9 seconds from launch through three fresh-process CPU replays. Peak host memory was 1.76 GiB with zero swap. Peak allocated GPU memory was 88.2 MiB. The four inference assets together occupy 3,378,764 bytes, including the count tables and all exemplar pixels. Each CPU replay reproduced the native answer and full ranking trace for its mode on the fixed training source. The assessor measures restoration on separate inscription groups. [First learned answer and ranks](fit_replay/learned.json) · [Count-control ranks](fit_replay/optical_count.json) · [Assessment design](../../references/obimd_sign_pair_assessment_protocol.md)

The facsimile images and edition annotations derive from KLOBIP/OBIMD, CC BY 4.0. The released data record the original piece, group and position of each training exemplar, the crop normalization and the upstream source hashes. [Exemplar provenance](../../references/evidence/obimd_gap_data/train.exemplars.json) · [Dataset card](../../datasets/ilm_etym/README.md) · [Upstream files](../../datasets/ilm_etym/sources.json)
