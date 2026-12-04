# Short definitions from a photographed seal character

The reader accepts a cropped seal headword and emits a pictured Chinese definition ending in 也. It estimates Xu Shen’s radical from the strokes, then combines the probabilities of short definitions learned for each possible radical. The tool also compares two proposed meanings on two photographs. Both commands restore the released CPU weights.

From the repository root, this example reads an original photograph of **刌**. It returns **斷也**, “to sever.” The edition has 切也, “to cut.” The answer directory contains the actual answer strip and a JSON record with the predicted radical, probability, contributing template and training witness. [Reviewed example](../../references/seal_radical_assessment_result.md)

```bash
python -m scripts.write_seal_radical \
  references/evidence/seal_radical_assessment/specimens/e26eeaea4833e6aae4ef92acd6fcd76e1ed2a2224c1a6bb8d24acb7cd2913fd9.jpg \
  --out-dir /tmp/seal-answer
```

For the same primary answer with a smaller in-memory candidate table, run `python -m scripts.read_seal_opening IMAGE --out-dir DIR`. The FIT-compiled index keeps 5,916 of the 348,750 possible wordings. All 1,386 original answer strips, probabilities and witnesses reproduced exactly. Median time for a warm batch of 48 crops was 0.325 seconds, compared with 0.474 seconds for exhaustive single-arm inference. [Serving replay](../../references/seal_radical_serving_replay_result.md) · [Pruning proof](../../references/seal_radical_serving_proof.md)

Use `--arm direct` for a probability-weighted vote of the 32 closest optical training examples, `--arm nearest` for the first such example, or `--arm prior` for the most frequent training wording. All four answers are available in Python from `ilm.seal_radical_reading.Reader.load().read(image_bytes)`, which returns a record and a dictionary of PNG bytes keyed by SHA-256. A blank crop produces an abstention.

With two candidate openings available, the following command reports all four likelihoods, the preferred one-to-one assignment and its fraction of the two products. Two zero products give a tie and a null fraction. The system expects original traditional characters and preserves the terminal 也.

```bash
python -m scripts.choose_seal_meaning first.jpg second.jpg --gloss 木根也 --gloss 温器也
```

The training bank contains 5,626 genuine photographed heads linked to their radical and opening. The resulting 4,303 templates distinguish literal material from replaceable radicals. The reader reproduced 55/1,386 held openings verbatim. On 48 distinct review families, two masked model readers each accepted five meanings. It assigned both supplied definitions correctly on 81 of the 90 pairs it resolved, with 602 further ties. All held free answers reproduced previously observed whole training wordings. [Free answers, supplied choices and timing](../../references/seal_radical_writer_result.md) · [Trained clauses](fit.json) · [Optical classifier](../seal_radical_eye/README.md) · [Standalone CLI replay](../../references/evidence/seal_radical_cli/README.md)

The source is the 1873 Chen Changzhi edition of Xu Shen’s *Shuowen Jiezi* held at Kyoto University’s Institute for Research in Humanities. CODH distributes the seal crops under CC BY-SA 4.0. Target clauses come from the separately attributed digital transcription. Display strips use modern glyphs from the released Noto and HanaMin inventory. The visual encoder was fitted earlier with paired atlas exemplars. [Original source, credit and terms](../../references/shuowen_codh_source_result.md) · [Encoder sources](../seal_gloss_reader/README.md) · [Font licences](../seal_gloss_ink/README.md)
