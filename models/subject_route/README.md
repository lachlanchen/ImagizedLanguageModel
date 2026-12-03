# Finding a shared subject on a pictured page

In “the band performed and left”, both verbs have the same actor. This reader takes an aligned image and a single marked verb. It estimates whether that verb has a shared subject, points to another pictured word as its governor, then chooses which participant to carry from the governor to the marked verb. The two PNG outputs contain word images selected directly from the page. A white output indicates a predicted absence. The accompanying JSON gives the probabilities of all pictured positions and absence for each role.

Run the following command from the repository root, using a fresh destination directory. The worked input is the original band source. Word 10 in clause 0 is “left”.

```bash
python -m scripts.read_routed_arguments \
  models/optical_event_arguments/examples/band_source.png \
  /tmp/ilm-routed-band --predicate 10
```

The corresponding writer reply is `models/optical_event_arguments/examples/band_reply.png`. Select clause 1 and word 3 there. The aligned page format has 32-pixel glyph cells, a blank cell between words and a blank row between clauses. Supply the zero-based verb position in its clause. The reader has no verb detector and these weights were trained on English.

The default combines `models/optical_event_arguments/ink.pkl` with this directory's `ink.pkl`. Pass `--router models/subject_route/geometry.pkl` to use the matched positional routing control with the same base reader. Both router files are trusted project pickles. Their digests and scikit-learn versions are recorded with the fits. The original direct reader remains separately callable with `python -m scripts.read_event_arguments`.

The training corpus contains 37,762 marked predicates, including 1,537 with an eligible shared subject. The router consumes the word pixels and the marked position at inference. Both role heads use the original reader. The experiment measures participants in already supplied clauses. Original writer replies and their scores remain available in the linked study. [Source preparation](../../references/evidence/subject_route/preparation.json) · [Estimation](../../references/subject_route_estimator.md) · [Held results and examples](../../references/learned_governing_subject_result.md)
