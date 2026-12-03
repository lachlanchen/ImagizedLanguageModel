# Chinese usage to an English definition

Two outside-panel examples show the command on real pictured usages of 言. The planner wrote “to say; to speak; to talk” for both examples. Whole-gloss retrieval returned “spoken language; speech” for both. [Yan input and output PNGs](examples/yan/README.md)

Give the writer one pictured Chinese headword and one pictured Chinese usage. It returns a complete English definition PNG and ends after the last glyph of its selected frame. The trace gives the predicted word as a sequence of tile hashes, the frame identifier, prefix and suffix lengths in tiles, the decision scores and whether the complete string occurred as a training gloss.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.write_usage_planner \
  --head head.png --example usage.png --output definition.png --trace definition.json
```

## CPU inference

The standalone package reads the same two grayscale PNGs as the evaluation. Python 3.10 and six CPU packages suffice. From the repository root, the commands below reproduce the released free answer for 言.

```sh
python3.10 -m venv /tmp/ilm-gloss-env
/tmp/ilm-gloss-env/bin/python -m pip install -r models/visual_usage_planner/requirements.txt
/tmp/ilm-gloss-env/bin/python -I models/visual_usage_planner/inference.pyz \
    --head models/visual_usage_writer/examples/yan/speaking/head.png \
    --example models/visual_usage_writer/examples/yan/speaking/example.png \
    --output /tmp/ilm-gloss.png
cmp /tmp/ilm-gloss.png models/visual_usage_planner/examples/yan/speaking/planned.png
```

For use outside the repository, take `inference.pyz`, `planner.joblib` and `requirements.txt` from this directory. Keep the checkpoint alongside the archive. The archive checks its digest before restoring it. In a clean CPU environment, all 408 planned replies, 408 retrieved replies and 408 plan traces matched the original run exactly. [Replay receipt](../../references/evidence/visual_usage_planner_replay/portable.json) · [Rebuild the source archive](../../scripts/package_usage_planner.py)

Inputs are grayscale PNG strips, 32 pixels high, one 32-by-32 tile per character, as in the Kaikki release. An all-white tile is a space. Headwords and usages may contain new tile images. The sparse reader recognizes exact training features, including the local context of a visible occurrence of the headword. If every feature is new, word planning uses the trained priors. Pass `--mode retrieval` to return a whole training gloss using the same source reader. The checkpoint contains the trained arrays and the native ink needed by both modes. Load this trusted joblib release with NumPy, SciPy, scikit-learn, joblib and Pillow. [Source and training protocol](../../references/visual_usage_planner_protocol.md) · [Native source examples and output archive](../../references/evidence/visual_usage_planner/freeze.json)

The training bank contains 36,808 usage–gloss links across 9,520 pictured headwords. A qualified same-head cue pair supplied the primary word for 968 rows. Exact pictured overlap with the row’s training translation supplied another 18,425. A further 16,264 used a word from the gloss alone. The remaining 1,151 contributed to complete-gloss retrieval. The 4,180 directions in 2,090 qualified pairs trained the source contrast term. These qualified pairs retain the original strict reading criterion. General word labels retain the actual tile sequence even where Latin and Cyrillic letters share the same ink. [Training receipt](fit.json) · [Cue qualification](../../references/kaikki_translation_cues_result.md)

The checkpoint has 6,112 word surfaces, 12,394 observed frames, 13,324 distinct complete training glosses and 123 output glyph surfaces. A prediction writes its selected frame’s prefix, the selected word, its suffix and EOS. A different combination can preserve the ink while changing the meaning or making the surrounding prose unsound. Of the 408 original development usages, 398 produced a complete training gloss and ten produced sequences absent from that inventory. These 408 predictions used 286 different words and 258 frames. On 113 of the 204 heads, exchanging the usage changed the emitted definition. All 408 planned replies ended, and 54 consisted solely of the planned word. A one-word answer earns meaning credit only if it sufficiently defines the pictured sense. [Frozen emissions](../../references/evidence/visual_usage_planner/emissions.json)

The checkpoint SHA-256 is `6fa9645ea397bf3fbfbba0975b56008985728102b0d2b01b3d7233742b3fb3be` (14,874,547 bytes). The fit and emission processes took 7.49 and 5.10 seconds respectively on one CPU, including interpreter startup and authentication. Peak process RSS was 895,968 KiB. The checkpoint and receipts retain their input hashes. The same development sources were evaluated in the preceding writing study. English Wiktionary contributors supplied the source material via Kaikki under CC BY-SA 4.0. [Data provenance](../../references/kaikki_chinese_senses_result.md)

Four planned replies exactly reproduced the attached English gloss. All four had appeared in training. Whole-gloss retrieval matched five, with three shared successes, one gain and two losses for planning. The exchanged usage and earlier free writer each matched zero. None of the four methods matched both glosses of a headword. Independent CPU replay reproduced all 408 plans and retrievals, all exchanged and prior controls, and all four invocations of the PNG CLI on the first head. [Exact assessment](../../references/evidence/visual_usage_planner_assessment/exact.json) · [CPU replay](../../references/evidence/visual_usage_planner_replay/replay.json)

On 48 usages from 24 development heads outside the earlier reading panel, one masked model reader credited seven planned definitions as complete, supported meanings. Retrieval also earned seven. Planning gained two and lost two against retrieval, with a paired headword-bootstrap interval of −8.33 to +8.33 percentage points. Both methods succeeded on both usages of the same two heads. The exchanged planner received four complete credits, and the earlier free writer received zero. Of the 48 planned replies, 47 were grammatical and 15 had at least a fitting cue. All seven complete successes reproduced training glosses. Only one newly combined reply appeared on this panel, and it did not earn full credit. The planner therefore missed the registered improvement criterion. The original images show the first gain on 球 and the first loss on 遞. [Assessment and reviewer limitations](../../references/visual_usage_planner_assessment_result.md) · [Original examples and controls](../../references/evidence/visual_usage_planner_assessment/specimens.zip)
