# A passage writer for historical dictionary evidence

Given three grayscale images, the writer selects a passage from the pictured *Kangxi zidian* entry to accompany a *Shuowen* lemma. The released checkpoint learned to choose passages. On all 74 usable study pages it copied one complete typeset line. It abstained on the 54 pages without a usable line. None of its training alignments yielded an admissible surrounding frame, so its output matched the plain quotation control on all 128 families. [Registered writer](../../references/duan_historical_passage_writer_protocol.md) · [Training receipt](fit.json) · [Native outputs](../../references/evidence/duan_historical_passage/pixels.zip)

## Run the checkpoint

From the repository root, run the following command. The example is the first family with usable evidence after the 24 reserved for masked reading, number 26 in the frozen order. Its source entry contains two complete renderable lines. The accompanying witness sidecar records the source text and its edition coordinates. The predictor receives only the three images. The command checks the supplied sidecar against the page after selecting its passage.

```sh
sample=models/duan_historical_passage/example
python -m scripts.write_historical_passage \
  --head "$sample/head.png" --lemma "$sample/lemma.png" \
  --page "$sample/page.png" --witness "$sample/witness.json" \
  --output /tmp/kangxi-answer.png --trace /tmp/kangxi-answer.json
cmp /tmp/kangxi-answer.png "$sample/answer.png"
```

The runtime uses Python, NumPy, SciPy and Pillow on CPU. The checkpoint is a trusted Python pickle. The trace reports exact output tile hashes, copy ranges, the source edition, the actual supplied entry and XML coordinates. An answer can cite a book through the Kangxi compilers and still explain a different sense of the headword. The output is a model-selected excerpt from the indicated witness. Duan Yucai’s authentic commentary supplies historical training examples; authorship of a model answer belongs to neither historical edition. [Source qualification and edition provenance](../../references/duan_kangxi_evidence_result.md)

Inputs are 32-pixel glyph cells, dark ink on white. The evidence page contains up to 32 intact source lines with their original characters, qualifiers and punctuation. A 32-pixel-high gray separator of intensity 191 marks a boundary across which a passage cannot be copied. Intensity 127 permits joining the two lines, subject to the 256-glyph answer limit. One white cell represents an unavailable page or an abstention. The returned half-open interval counts source lines from zero. [Native interface](../../scripts/write_historical_passage.py) · [Example sidecar](example/witness.json)

## Training and output coverage

The initial population comprised 9,710 authentic note links on 4,018 training headwords. Requiring a complete line preserved attribution context but reduced availability. Of these links, 1,916 had no usable page, 2,710 had no eligible target windows on an available page, and 4,916 had no positive five-glyph witness. Of the 168 links with a witness, 151 supplied strict preferences over other candidates. The selector fit 450 comparisons on 146 headwords. All 168 residual training frames fell outside the registered emission grammar. The 204 training headwords that could not themselves be typeset retained their pictured lemmata and note links. The stored checkpoint contains the fitted ranking weights and training document frequencies. [Fit record](fit.json) · [Learning implementation](../../ilm/visual_lm/duan_historical_passage.py)

The 128 reserved families supplied 146 usable complete lines on 74 pages, with zero joinable pairs. The learned chooser and the lexical BM25 control gave different output pixels on 14 families. Exchanging the entire source page changed 106 outputs. Each of the 74 nonempty learned answers was absent as a complete note from the training bank and present verbatim on its pictured evidence page. An independent masked assessment measures whether the selected passage explains the requested lemma and preserves the relevant historical attribution. [Family selection and earlier image exposure](../../references/evidence/classical_evidence_assessment/source_check.json) · [Assessment criteria](../../references/classical_evidence_assessment_protocol.md)

The first disagreement with BM25 outside the masked 24 occurred at family 57, 虎. The lemma calls the tiger the ruler of mountain beasts and analyzes its written form. The learned chooser copied a place-name account of Tiger Hill in which a white tiger appears. BM25 selected the *Pianhai* passage about the tiger’s feet resembling a person, directly addressing the graphic analysis. Both outputs preserve an actual citation. Only the second passage addresses that part of the lemma. Their respective source lines are 24 and 28 in `kx01-09-02.xml`. This single comparison illustrates how passage choice can fail even when copying is exact. [Archived case `duan/3102/source/0`](../../references/evidence/duan_historical_passage/emissions.json)

## Reproduction and cost

The serial fit used 9.00 seconds for data preparation and 0.53 seconds for fitting and saving. Peak process RSS reached 574 MiB. The first generation attempt stopped when its verifier compared a list returned by the previous writer with a tuple returned by the PNG reader. The corrected verifier restored the existing checkpoint and generated the complete panel in 8.55 seconds. These stage timings exclude the interrupted generation and the earlier independent source qualification. The run used one CPU with a 4 GiB address-space ceiling. [Original fit bindings](fit.json) · [Final emitter bindings](../../references/evidence/duan_historical_passage/freeze.json)

Every one of the 640 outputs replayed byte for byte from its frozen native inputs. The replay checked 653 distinct archived image digests and exercised the normal command-line interface with the first usable page. The archive addresses each PNG by its SHA-256 and the emission ledger records all five roles for every family. The scorer can use documented optical readbacks, including character alternatives for identical tiles. [Replay receipt](../../references/evidence/duan_historical_passage/replay.json) · [Emission ledger](../../references/evidence/duan_historical_passage/emissions.json)

The typeset Kangxi excerpts and images adapt the 中華開放古籍協會 Open Kangxi transcription of the Tongwen Shuju edition, revision `d64472a760b90088a2d00fb452485340e57ca74b`. They carry the digital edition’s reported CC BY-SA 3.0 attribution and share-alike notice. The XML repository specifies GPLv3. The *Shuowen* and Duan materials use the documented shuowen.org transcription and the Noto Sans CJK TC renderer. [Edition and licensing evidence](../../references/duan_kangxi_evidence_result.md) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
