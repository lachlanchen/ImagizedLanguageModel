# Reading the participants of a pictured verb

Give the reader an aligned English page and the position of a verb. It returns two PNGs containing the word ink selected for each role. A white tile means the reader assigned that role to the absent outcome. The JSON file gives each selected zero-based position, its probability and the complete distribution over words followed by absence. A selected word can contain unfamiliar ink. The page uses 32-pixel glyph cells with a blank cell between words. Text wrapping preserves word order. A blank row separates clauses.

From the repository root, this command reads the original pictured source from the band experiment. Word 10 is the verb “left”.

```bash
python -m scripts.read_event_arguments \
  models/optical_event_arguments/examples/band_source.png \
  /tmp/ilm-band-source --predicate 10
```

The earlier writer's actual answer has two sentences. To read the predicate in its second sentence, use the original answer image and select clause 1.

```bash
python -m scripts.read_event_arguments \
  models/optical_event_arguments/examples/band_reply.png \
  /tmp/ilm-band-reply --clause 1 --predicate 3
```

Supply a new output directory for each reading. The default loads the optical model, `ink.pkl`. The matched control, `geometry.pkl`, scores positions and absence from sentence layout. Both are Python pickle artifacts from this project. Load a trusted copy with the corresponding scikit-learn version recorded in its fit receipt. The executable reads the word pixels directly. The operator supplies the marked predicate.

On the independent PUD texts the optical reader recovered both labelled roles at 1,323/2,109 predicates, against 448/2,109 for geometry alone. It still omitted the band as actor on the complete coordinated source. [Real outputs, error counts and limitations](../../references/optical_event_arguments_result.md)

The optical fit uses smoothed lexical and suffix statistics learned from 37,762 annotated predicate occurrences in 15,766 pictured English sentences. Each of its two fitted tree ensembles scores all possible head-word positions plus absence. A registered training-only cross-fit supplies the lexical rates. The figures and reports distinguish exact position from identical ink at another position. The grammatical labels describe overt dependencies and inheritance under coordination. Other kinds of understood subjects and homonymous word images limit a semantic interpretation. [Estimator](../../references/optical_event_argument_estimator.md) · [Data construction, source-level counts and digests](../../references/evidence/optical_event_arguments/preparation.json) · [Decision criteria](../../references/optical_event_arguments_protocol.md)

The English Web Treebank annotations are CC BY-SA 4.0 with separate underlying text rights. GUM uses CC BY-NC-SA 4.0 and records particulars by contributing genre. The third evaluation uses the English Parallel Universal Dependencies treebank, whose sentences come from news and Wikipedia. The included model examples showing the band use the previously released pictured Wikipedia source and writer output from DiscoFuse, CC BY-SA 3.0. Consult each source's own terms when reusing its records. [EWT attribution](https://github.com/UniversalDependencies/UD_English-EWT/blob/4dc8e10cf32352e11ab2c46e024b19853b91546e/README.md) · [GUM licence](https://github.com/UniversalDependencies/UD_English-GUM/blob/34d01cb603867d0c085896e8286a0fe01229fa37/LICENSE.txt) · [PUD source](https://github.com/UniversalDependencies/UD_English-PUD/tree/6e328e8195c04a297c1e375d21fe663be1ce6178) · [Original free reply](../../references/finite_subject_writer_result.md)
